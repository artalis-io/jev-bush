/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 23eecb5 test/formal_logger.c; shared-component candidate.
 * Observe canonical logger C boundaries, never substitute a queue algorithm. */
#define _POSIX_C_SOURCE 200809L
#include "../apps/serve/serve_log.h"
#include <assert.h>
#include <errno.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>

static void jb_logger_loaded(const volatile atomic_uint *, memory_order);
static void jb_logger_storing(volatile atomic_uint *, unsigned, memory_order);

static unsigned jb_logger_load_uint(const volatile atomic_uint *p, memory_order o) {
    unsigned v = atomic_load_explicit(p, o);
    jb_logger_loaded(p, o);
    return v;
}

static bool jb_logger_load_bool(const volatile atomic_bool *p, memory_order o) {
    return atomic_load_explicit(p, o);
}

static void jb_logger_store_uint(volatile atomic_uint *p, unsigned v, memory_order o) {
    jb_logger_storing(p, v, o);
    atomic_store_explicit(p, v, o);
}

static void jb_logger_store_bool(volatile atomic_bool *p, bool v, memory_order o) {
    atomic_store_explicit(p, v, o);
}

static ssize_t jb_logger_write(int, const void *, size_t);
static int jb_logger_signal(pthread_cond_t *);
static int jb_logger_wait(pthread_cond_t *, pthread_mutex_t *, const struct timespec *);
static int jb_logger_join(pthread_t, void **);
static void jb_logger_free(void *);
#undef atomic_load_explicit
#undef atomic_store_explicit
#define JB_LOGGER_LOAD(p, o)                                                                       \
    _Generic((p),                                                                                  \
        atomic_uint *: jb_logger_load_uint,                                                        \
        const atomic_uint *: jb_logger_load_uint,                                                  \
        atomic_bool *: jb_logger_load_bool,                                                        \
        const atomic_bool *: jb_logger_load_bool)(p, o)
#define JB_LOGGER_STORE(p, v, o)                                                                   \
    _Generic((p), atomic_uint *: jb_logger_store_uint, atomic_bool *: jb_logger_store_bool)(p, v, o)
#define atomic_load_explicit JB_LOGGER_LOAD
#define atomic_store_explicit JB_LOGGER_STORE
#define write jb_logger_write
#define pthread_cond_signal jb_logger_signal
#define pthread_cond_timedwait jb_logger_wait
#define pthread_join jb_logger_join
#define free jb_logger_free
#include "../apps/serve/serve_log.c"
/* Keep typed aliases: GCC implicit atomic macros expand through the explicit forms. */
#undef write
#undef pthread_cond_signal
#undef pthread_cond_timedwait
#undef pthread_join
#undef free

static jb_serve_log *jb_logger_target;
static unsigned jb_logger_role, jb_logger_edges = 15, jb_logger_seen, jb_logger_order = 3;
static unsigned jb_logger_marker, jb_logger_expected, jb_logger_captured, jb_logger_fifo;
static unsigned jb_logger_mode, jb_logger_calls;
static bool jb_logger_drop_signals, jb_logger_joined, jb_logger_freed, jb_logger_fail_join;
static atomic_bool jb_logger_waiting, jb_logger_writing;
static atomic_uint jb_logger_lines;
static unsigned jb_logger_accepted, jb_logger_dequeued, jb_logger_discarded;

static void jb_logger_loaded(const volatile atomic_uint *p, memory_order o) {
    if (!jb_logger_role || !jb_logger_target)
        return;
    unsigned bit = jb_logger_role == 1 && p == &jb_logger_target->read      ? 1
                   : jb_logger_role == 2 && p == &jb_logger_target->written ? 4
                                                                            : 0;
    jb_logger_seen |= bit;
    if (o != memory_order_acquire)
        jb_logger_edges &= ~bit;
}

static void jb_logger_storing(volatile atomic_uint *p, unsigned v, memory_order o) {
    (void)v;
    if (!jb_logger_role || !jb_logger_target)
        return;
    jb_serve_log *l = jb_logger_target;
    if (jb_logger_role == 1 && p == &l->written) {
        jb_logger_seen |= 2;
        if (o != memory_order_release)
            jb_logger_edges &= ~2u;
        unsigned w = atomic_load(&l->written);
        if (l->records[w % JB_SERVE_LOG_RECORDS].input_tokens != jb_logger_marker)
            jb_logger_order &= ~1u;
    }
    if (jb_logger_role == 2 && p == &l->read) {
        jb_logger_seen |= 8;
        if (o != memory_order_release)
            jb_logger_edges &= ~8u;
        /* A producer may reuse this slot immediately after reclamation. The
         * writer must already have its own full copy before publishing read. */
        l->records[atomic_load(&l->read) % JB_SERVE_LOG_RECORDS].input_tokens = 999999;
    }
}

static ssize_t jb_logger_write(int fd, const void *data, size_t n) {
    if (jb_logger_role == 2) {
        const char *s = strstr(data, "\"input_tokens\":");
        unsigned id = s ? (unsigned)strtoul(s + strlen("\"input_tokens\":"), NULL, 10) : 0;
        jb_logger_fifo &= id == ++jb_logger_expected;
        if (id == 999999)
            jb_logger_order &= ~2u;
        jb_logger_captured++;
        return (ssize_t)n;
    }
    atomic_store(&jb_logger_writing, true);
    unsigned call = jb_logger_calls++;
    if (jb_logger_mode == 1 && !call) {
        errno = EINTR;
        return -1;
    }
    if (jb_logger_mode == 5)
        return 0;
    if (jb_logger_mode == 2 && call) {
        errno = EIO;
        return -1;
    }
    size_t take = jb_logger_mode == 1 || jb_logger_mode == 2 ? 1 : n;
    ssize_t result = write(fd, data, take);
    if (result > 0)
        for (ssize_t i = 0; i < result; i++)
            if (((const char *)data)[i] == '\n')
                atomic_fetch_add(&jb_logger_lines, 1);
    return result;
}

static int jb_logger_signal(pthread_cond_t *c) {
    return jb_logger_drop_signals ? 0 : pthread_cond_signal(c);
}

static int jb_logger_wait(pthread_cond_t *c, pthread_mutex_t *g, const struct timespec *t) {
    atomic_store(&jb_logger_waiting, true);
    return pthread_cond_timedwait(c, g, t);
}

static int jb_logger_join(pthread_t t, void **result) {
    if (jb_logger_fail_join) {
        jb_logger_fail_join = false;
        return EBUSY;
    }
    int status = pthread_join(t, result);
    if (!status)
        jb_logger_joined = true;
    return status;
}

static void jb_logger_free(void *p) {
    if (p == jb_logger_target) {
        assert(jb_logger_joined);
        jb_logger_accepted = atomic_load(&jb_logger_target->written);
        jb_logger_dequeued = atomic_load(&jb_logger_target->read);
        unsigned lines = atomic_load(&jb_logger_lines);
        assert(lines <= jb_logger_dequeued && jb_logger_dequeued <= jb_logger_accepted);
        jb_logger_discarded = jb_logger_accepted - lines;
        jb_logger_freed = true;
        jb_logger_target = NULL;
    }
    free(p);
}

static jb_http_observation jb_logger_record(unsigned id) {
    jb_http_observation r = {0};
    strcpy(r.request_id, "req-logger");
    strcpy(r.build_id, "test-build");
    strcpy(r.model_id, "test-model");
    r.event = JB_HTTP_FINISHED;
    r.outcome = JB_HTTP_COMPLETED;
    r.usage_valid = 1;
    r.input_tokens = id;
    return r;
}

static int jb_logger_export(void) {
    const unsigned positions[] = {0, 1, 63, UINT_MAX - 1, UINT_MAX};
    puts("{\"domain\":[");
    unsigned row = 0;
    for (unsigned i = 0; i < 5; i++)
        for (unsigned d = 0; d <= 64; d++)
            for (unsigned s = 0; s < 2; s++)
                printf("%s[%u,%u,%u]", row++ ? "," : "", positions[i], d, s);
    puts("],\"rows\":[");
    row = 0;
    for (unsigned i = 0; i < 5; i++)
        for (unsigned d = 0; d <= 64; d++)
            for (unsigned s = 0; s < 2; s++) {
                unsigned w = positions[i], r = w - d;
                jb_serve_log log = {0};
                assert(!pthread_mutex_init(&log.gate, NULL));
                assert(!pthread_cond_init(&log.changed, NULL));
                atomic_init(&log.read, r);
                atomic_init(&log.written, w);
                atomic_init(&log.stop, s != 0);
                atomic_init(&log.exited, false);
                for (unsigned k = 0; k < d; k++)
                    log.records[(r + k) % 64] = jb_logger_record(k + 1);
                jb_http_observation record = jb_logger_record(d + 1);
                jb_logger_target = &log;
                jb_logger_role = 1;
                jb_logger_marker = d + 1;
                unsigned accepted = !jb_serve_log_observe(&log, &record);
                unsigned after = atomic_load(&log.written), slot = 64;
                if (accepted)
                    for (unsigned k = 0; k < 64; k++)
                        if (log.records[k].input_tokens == d + 1)
                            slot = k;
                record.input_tokens = 999999;
                atomic_store(&log.stop, true);
                jb_logger_role = 2;
                jb_logger_captured = jb_logger_expected = 0;
                jb_logger_fifo = 1;
                jb_serve_log_writer(&log);
                printf("%s[%u,%u,%u,%u,%u,%u,%u,%u]", row++ ? "," : "", w, d, s, accepted, after,
                       slot, jb_logger_captured, jb_logger_fifo);
                jb_logger_target = NULL;
                jb_logger_role = 0;
                pthread_cond_destroy(&log.changed);
                pthread_mutex_destroy(&log.gate);
            }
    printf("],\"edges\":%u,\"seen\":%u,\"order\":%u,\"uint_max\":%u}\n", jb_logger_edges,
           jb_logger_seen, jb_logger_order, UINT_MAX);
    return 0;
}

static void jb_logger_reset(unsigned mode) {
    jb_logger_target = NULL;
    jb_logger_role = 0;
    jb_logger_mode = mode;
    jb_logger_calls = 0;
    jb_logger_drop_signals = jb_logger_joined = jb_logger_freed = jb_logger_fail_join = false;
    atomic_store(&jb_logger_waiting, false);
    atomic_store(&jb_logger_writing, false);
    atomic_store(&jb_logger_lines, 0);
}

static void jb_logger_until(atomic_bool *flag) {
    for (unsigned i = 0; i < 2000 && !atomic_load(flag); i++) {
        struct timespec pause = {0, 1000000};
        nanosleep(&pause, NULL);
    }
    assert(atomic_load(flag));
}

static void jb_logger_schedules(void) {
    for (unsigned mode = 0; mode <= 5; mode++) {
        jb_logger_reset(mode);
        FILE *sink = tmpfile();
        assert(sink);
        jb_logger_drop_signals = mode == 3;
        jb_serve_log *log = jb_serve_log_start(fileno(sink));
        assert(log);
        jb_logger_target = log;
        if (mode == 3)
            jb_logger_until(&jb_logger_waiting);
        jb_http_observation record = jb_logger_record(1);
        if (mode == 4)
            strcpy(record.build_id, "invalid\nlabel");
        assert(!jb_serve_log_observe(log, &record));
        if (mode == 3) {
            for (unsigned i = 0; i < 2000 && !atomic_load(&jb_logger_lines); i++) {
                struct timespec pause = {0, 1000000};
                nanosleep(&pause, NULL);
            }
            assert(atomic_load(&jb_logger_lines) == 1);
        }
        jb_logger_fail_join = mode == 0;
        if (jb_logger_fail_join) {
            assert(!jb_serve_log_stop(&log) && log && !jb_logger_freed);
        }
        assert(jb_serve_log_stop(&log) && !log && jb_logger_freed);
        assert(jb_logger_accepted == 1 && jb_logger_dequeued == 1);
        assert(jb_logger_discarded == (mode == 2 || mode == 4 || mode == 5));
        if (mode == 2) {
            assert(ftell(sink) == 1); /* Partial output is not a written record. */
        }
        fclose(sink);
    }
    jb_logger_reset(0);
    int pipes[2];
    assert(!pipe(pipes));
    int flags = fcntl(pipes[1], F_GETFL);
    assert(flags >= 0 && !fcntl(pipes[1], F_SETFL, flags | O_NONBLOCK));
    char fill[4096] = {0};
    while (write(pipes[1], fill, sizeof fill) > 0) {
    }
    assert(errno == EAGAIN && !fcntl(pipes[1], F_SETFL, flags));
    jb_serve_log *log = jb_serve_log_start(pipes[1]);
    assert(log);
    jb_logger_target = log;
    jb_http_observation record = jb_logger_record(1);
    assert(!jb_serve_log_observe(log, &record));
    jb_logger_until(&jb_logger_writing);
    for (unsigned i = 0; i < 64; i++)
        assert(!jb_serve_log_observe(log, &record));
    assert(!jb_serve_log_stop(&log) && !log && jb_logger_freed);
    assert(jb_logger_accepted == 65 && jb_logger_dequeued == 1 && jb_logger_discarded == 65);
    close(pipes[0]);
    close(pipes[1]);
    puts("Logger C schedules: missed wakes, partial/EINTR/error writes, join retention and "
         "cancellation dispositions passed");
}

int main(int argc, char **argv) {
    if (argc == 2 && !strcmp(argv[1], "--export"))
        return jb_logger_export();
    jb_logger_schedules();
    return 0;
}
