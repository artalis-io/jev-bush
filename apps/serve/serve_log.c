/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 23eecb5 apps/serve/serve_log.c; shared-component candidate.
 * Adapted: decision fields (route, native state, input/prefill tokens, result bytes). */
#define _POSIX_C_SOURCE 200809L
#include "serve_log.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <inttypes.h>
#include <unistd.h>
#include <fcntl.h>
#include <errno.h>
#include <signal.h>
#include <time.h>
#define JB_SERVE_LOG_RECORDS 64

struct jb_serve_log {
    pthread_t worker;
    pthread_mutex_t gate;
    pthread_cond_t changed;
    atomic_bool exited;
    atomic_bool stop;
    atomic_uint read, written;
    int fd;
    jb_http_observation records[JB_SERVE_LOG_RECORDS];
};

static bool jb_serve_log_label(const char *s, size_t capacity) {
    size_t n = strnlen(s, capacity);
    if (!n || n == capacity)
        return false;
    for (size_t i = 0; i < n; i++)
        if (!((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= 'A' && s[i] <= 'Z') ||
              (s[i] >= '0' && s[i] <= '9') || s[i] == '-' || s[i] == '_' || s[i] == '.'))
            return false;
    return true;
}

static const char *jb_serve_log_value(char out[32], uint64_t value, bool known) {
    if (known)
        snprintf(out, 32, "%" PRIu64, value);
    else
        strcpy(out, "null");
    return out;
}

size_t jb_serve_log_format(const jb_http_observation *o, char *out, size_t capacity) {
    if (!o || !out || !capacity || !jb_serve_log_label(o->request_id, sizeof o->request_id) ||
        !jb_serve_log_label(o->build_id, sizeof o->build_id) ||
        !jb_serve_log_label(o->model_id, sizeof o->model_id))
        return 0;
    char elapsed[32], queue[32], first[32], response[32], run[32], input[32], prefill[32],
        result[32];
    int n = snprintf(
        out, capacity,
        "{\"schema_version\":1,\"type\":\"request\",\"event\":\"%s\",\"route\":\"%s\","
        "\"request_id\":\"%s\",\"build_id\":\"%s\","
        "\"model_id\":\"%s\",\"outcome\":\"%s\",\"error_code\":\"%s\",\"http_status\":%u,"
        "\"response_complete\":%s,\"native_called\":%s,\"cleanup_complete\":%s,"
        "\"native_reason\":%u,\"native_status\":%u,\"close_status\":%u,\"native_state\":%u,"
        "\"elapsed_ns\":%s,\"queue_ns\":%s,\"first_output_ns\":%s,\"first_response_ns\":%s,"
        "\"run_ns\":%s,\"input_tokens\":%s,\"prefill_tokens\":%s,\"result_bytes\":%s}\n",
        jb_http_event_name(o->event), jb_http_route_name(o->route), o->request_id, o->build_id,
        o->model_id, jb_http_outcome_name(o->outcome), jb_http_error_name(o->error_code),
        o->http_status,
        o->event == JB_HTTP_FINISHED ? (o->response_complete ? "true" : "false") : "null",
        o->native_called ? "true" : "false", o->cleanup_complete ? "true" : "false",
        o->native_reason, o->native_status, o->close_status, o->native_state,
        jb_serve_log_value(elapsed, o->elapsed_ns, o->elapsed_valid),
        jb_serve_log_value(queue, o->queue_ns, o->cleanup_complete),
        jb_serve_log_value(first, o->first_output_ns, o->first_output),
        jb_serve_log_value(response, o->first_response_ns, o->first_response),
        jb_serve_log_value(run, o->run_ns, o->native_called && o->cleanup_complete && o->run_ns),
        jb_serve_log_value(input, o->input_tokens, o->usage_valid),
        jb_serve_log_value(prefill, o->prefill_tokens, o->usage_valid),
        jb_serve_log_value(result, o->result_bytes, o->usage_valid));
    return n > 0 && (size_t)n < capacity ? (size_t)n : 0;
}

static void *jb_serve_log_writer(void *context) {
    jb_serve_log *log = context;
    pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, NULL);
    sigset_t mask;
    sigemptyset(&mask);
    sigaddset(&mask, SIGPIPE);
    pthread_sigmask(SIG_BLOCK, &mask, NULL);
    for (;;) {
        pthread_mutex_lock(&log->gate);
        while (atomic_load_explicit(&log->read, memory_order_relaxed) ==
                   atomic_load_explicit(&log->written, memory_order_acquire) &&
               !atomic_load(&log->stop)) {
            /* The producer never takes this wait-only mutex. A signal between
             * the predicate and wait may be lost, so periodically recheck the
             * durable queue state rather than relying on notification delivery. */
            struct timespec until;
            clock_gettime(CLOCK_REALTIME, &until);
            until.tv_nsec += 10000000;
            if (until.tv_nsec >= 1000000000) {
                until.tv_sec++;
                until.tv_nsec -= 1000000000;
            }
            pthread_cond_timedwait(&log->changed, &log->gate, &until);
        }
        unsigned read = atomic_load_explicit(&log->read, memory_order_relaxed);
        bool empty = read == atomic_load_explicit(&log->written, memory_order_acquire);
        pthread_mutex_unlock(&log->gate);
        if (empty && atomic_load(&log->stop))
            break;
        jb_http_observation record = log->records[read % JB_SERVE_LOG_RECORDS];
        /* Release the slot only after its bounded record has been copied. */
        atomic_store_explicit(&log->read, read + 1, memory_order_release);
        char line[2048];
        size_t n = jb_serve_log_format(&record, line, sizeof line), at = 0;
        while (at < n) {
            /* Only this diagnostics write is cancellable. No lock, allocator,
             * provider handle or caller-owned request is held here. */
            pthread_setcancelstate(PTHREAD_CANCEL_ENABLE, NULL);
            ssize_t written = write(log->fd, line + at, n - at);
            pthread_setcancelstate(PTHREAD_CANCEL_DISABLE, NULL);
            if (written < 0 && errno == EINTR)
                continue;
            if (written <= 0)
                break; /* Diagnostics are best effort, never authority. */
            at += (size_t)written;
        }
    }
    atomic_store(&log->exited, true);
    return NULL;
}

jb_serve_log *jb_serve_log_start(int fd) {
    jb_serve_log *log = calloc(1, sizeof *log);
    if (!log)
        return NULL;
    log->fd = fd;
    atomic_init(&log->exited, false);
    atomic_init(&log->stop, false);
    atomic_init(&log->read, 0);
    atomic_init(&log->written, 0);
    if (pthread_mutex_init(&log->gate, NULL)) {
        free(log);
        return NULL;
    }
    if (pthread_cond_init(&log->changed, NULL)) {
        pthread_mutex_destroy(&log->gate);
        free(log);
        return NULL;
    }
    if (pthread_create(&log->worker, NULL, jb_serve_log_writer, log)) {
        pthread_cond_destroy(&log->changed);
        pthread_mutex_destroy(&log->gate);
        free(log);
        return NULL;
    }
    return log;
}

int jb_serve_log_observe(void *context, const jb_http_observation *record) {
    jb_serve_log *log = context;
    if (!log || !record || atomic_load(&log->stop))
        return 1;
    /* One serialized HTTP loop publishes; the diagnostics writer consumes.
     * Writer scheduling/locking is never a reason to reject available capacity. */
    unsigned written = atomic_load_explicit(&log->written, memory_order_relaxed);
    unsigned read = atomic_load_explicit(&log->read, memory_order_acquire);
    if ((unsigned)(written - read) == JB_SERVE_LOG_RECORDS)
        return 1;
    log->records[written % JB_SERVE_LOG_RECORDS] = *record;
    atomic_store_explicit(&log->written, written + 1, memory_order_release);
    pthread_cond_signal(&log->changed);
    return 0;
}

int jb_serve_log_stop(jb_serve_log **pointer) {
    if (!pointer || !*pointer)
        return 1;
    jb_serve_log *log = *pointer;
    pthread_mutex_lock(&log->gate);
    atomic_store(&log->stop, true);
    pthread_cond_signal(&log->changed);
    pthread_mutex_unlock(&log->gate);
    for (unsigned i = 0; i < 10 && !atomic_load(&log->exited); i++) {
        struct timespec pause = {0, 10000000};
        nanosleep(&pause, NULL);
    }
    int flushed = atomic_load(&log->exited);
    if (!flushed)
        pthread_cancel(log->worker); /* Diagnostics thread only. */
    if (pthread_join(log->worker, NULL))
        return 0; /* Never free a live writer. */
    *pointer = NULL;
    pthread_cond_destroy(&log->changed);
    pthread_mutex_destroy(&log->gate);
    free(log);
    return flushed;
}

int jb_serve_log_namespace(char out[33]) {
    unsigned char random[16];
    size_t at = 0;
    int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0)
        return -1;
    while (at < sizeof random) {
        ssize_t n = read(fd, random + at, sizeof random - at);
        if (n < 0 && errno == EINTR)
            continue;
        if (n <= 0) {
            close(fd);
            return -1;
        }
        at += (size_t)n;
    }
    close(fd);
    static const char hex[] = "0123456789abcdef";
    for (size_t i = 0; i < sizeof random; i++) {
        out[2 * i] = hex[random[i] >> 4];
        out[2 * i + 1] = hex[random[i] & 15];
    }
    out[32] = 0;
    return 0;
}
