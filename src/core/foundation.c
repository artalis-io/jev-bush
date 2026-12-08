/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "core/internal.h"

#ifdef JB_PROFILE
JB_INTERNAL _Thread_local JBProfile *jb_profile_active;
#endif

static _Thread_local JBErrorFrame *jb_error_frame;
static _Thread_local jb_status jb_error_status;
JB_INTERNAL _Thread_local char jb_error_message[JB_ERROR_MESSAGE_BYTES];
static _Thread_local JBAllocation *jb_tracked;
static _Thread_local uint64_t jb_allocation_sequence;
JB_INTERNAL _Thread_local const jb_allocator *jb_active_allocator;
static _Thread_local JBCleanup jb_cleanup_stack[JB_CLEANUP_STACK_MAX];
static _Thread_local unsigned jb_cleanup_count;

static void *jb_system_allocate(void *context, size_t size) {
    (void)context;
    return malloc(size);
}

static void *jb_system_reallocate(void *context, void *allocation, size_t size) {
    (void)context;
    return realloc(allocation, size);
}

static void jb_system_release(void *context, void *allocation) {
    (void)context;
    free(allocation);
}

JB_INTERNAL const jb_allocator jb_system_allocator = {
    sizeof(jb_allocator), NULL, jb_system_allocate, jb_system_reallocate, jb_system_release};

static const jb_allocator *jb_allocator_current(void) {
    return jb_active_allocator ? jb_active_allocator : &jb_system_allocator;
}

static int jb_in_parallel(void) {
#ifdef _OPENMP
    return omp_in_parallel();
#else
    return 0;
#endif
}

/* die() must never run inside an OpenMP parallel region: workers have no
 * error frame, and a longjmp out of the region is undefined. Reaching it
 * there is an engine bug; stop loudly. */
static void jb_forbid_parallel(const char *a, const char *b) {
    if (jb_in_parallel()) {
        fprintf(stderr, "jb: internal error: failure inside a parallel region: %s%s%s\n", a,
                b ? ": " : "", b ? b : "");
        abort();
    }
}

JB_INTERNAL JB_NORETURN void die(const char *s) {
    jb_forbid_parallel(s, NULL);
    if (jb_error_frame) {
        snprintf(jb_error_message, sizeof jb_error_message, "%s", s);
        longjmp(jb_error_frame->jump, 1);
    }
    fprintf(stderr, "jb: %s\n", s);
    exit(2);
}

JB_INTERNAL JB_NORETURN void die2(const char *a, const char *b) {
    jb_forbid_parallel(a, b);
    if (jb_error_frame) {
        snprintf(jb_error_message, sizeof jb_error_message, "%s: %s", a, b);
        longjmp(jb_error_frame->jump, 1);
    }
    fprintf(stderr, "jb: %s: %s\n", a, b);
    exit(2);
}

JB_INTERNAL JB_NORETURN void die_status(jb_status status, const char *message) {
    if (jb_error_frame)
        jb_error_status = status;
    die(message);
}

JB_INTERNAL JB_NORETURN void die2_status(jb_status status, const char *a, const char *b) {
    if (jb_error_frame)
        jb_error_status = status;
    die2(a, b);
}

#ifndef JB_NO_MAIN
JB_INTERNAL void flush_output(void) {
    if (fflush(stdout) == EOF || ferror(stdout))
        die("cannot write output");
}
#endif

static void jb_link(JBAllocation *a) {
    a->link.previous = NULL;
    a->link.next = jb_tracked;
    if (jb_tracked)
        jb_tracked->link.previous = a;
    jb_tracked = a;
}

static void jb_unlink(JBAllocation *a) {
    if (a->link.previous)
        a->link.previous->link.next = a->link.next;
    else
        jb_tracked = a->link.next;
    if (a->link.next)
        a->link.next->link.previous = a->link.previous;
}

JB_INTERNAL JB_NORETURN void jb_out_of_memory(void) {
    if (jb_error_frame)
        jb_error_status = JB_ERROR_OUT_OF_MEMORY;
    die("out of memory");
}

/* Returns NULL on failure, for callers that must release something else
 * (an open file) before reporting out of memory. */
JB_INTERNAL void *jb_try_allocate(size_t n, int clear) {
    if (n > SIZE_MAX - sizeof(JBAllocation))
        return NULL;
#ifdef JB_PROFILE
    uint64_t start = now_ns();
#endif
    const jb_allocator *allocator = jb_allocator_current();
    JBAllocation *a = allocator->allocate(allocator->context, sizeof *a + n);
#ifdef JB_PROFILE
    if (jb_profile_active) {
        jb_profile_active->alloc_ns += now_ns() - start;
        jb_profile_active->alloc_calls++;
        jb_profile_active->hot_alloc_calls += (uint64_t)jb_profile_active->hot;
    }
#endif
    if (!a)
        return NULL;
    if (clear)
        memset(a, 0, sizeof *a + n);
    a->link.allocator = *allocator;
    a->link.size = n;
    a->link.sequence = ++jb_allocation_sequence;
#ifndef NDEBUG
    /* Allocations inside parallel regions stay untracked, so a later failure
     * of the call could not release them. None exist; keep it that way. */
    if (jb_error_frame && jb_in_parallel()) {
        fprintf(stderr, "jb: internal error: allocation inside a parallel region\n");
        abort();
    }
#endif
    a->link.tracked = jb_error_frame && !jb_in_parallel();
    a->link.previous = a->link.next = NULL;
    if (a->link.tracked)
        jb_link(a);
    return a + 1;
}

static void *jb_allocate(size_t n, int clear) {
    void *p = jb_try_allocate(n, clear);
    if (!p)
        jb_out_of_memory();
    return p;
}

JB_INTERNAL void *xmalloc(size_t n) {
    return jb_allocate(n ? n : 1, 0);
}

JB_INTERNAL void *xcalloc(size_t n, size_t z) {
    if (!n)
        n = 1;
    if (z && n > SIZE_MAX / z)
        jb_out_of_memory();
    return jb_allocate(n * z, 1);
}

JB_INTERNAL char *xstrdup(const char *s) {
    size_t n = strlen(s) + 1;
    char *z = xmalloc(n);
    memcpy(z, s, n);
    return z;
}

JB_INTERNAL void *xrealloc(void *p, size_t n) {
    if (!p)
        return xmalloc(n);
    if (!n)
        n = 1;
    if (n > SIZE_MAX - sizeof(JBAllocation))
        jb_out_of_memory();
    JBAllocation *a = (JBAllocation *)p - 1;
    int tracked = a->link.tracked;
    if (tracked)
        jb_unlink(a);
#ifdef JB_PROFILE
    uint64_t start = now_ns();
#endif
    JBAllocation *b = a->link.allocator.reallocate(a->link.allocator.context, a, sizeof *a + n);
#ifdef JB_PROFILE
    if (jb_profile_active) {
        jb_profile_active->alloc_ns += now_ns() - start;
        jb_profile_active->alloc_calls++;
        jb_profile_active->hot_alloc_calls += (uint64_t)jb_profile_active->hot;
    }
#endif
    if (!b) {
        if (tracked)
            jb_link(a);
        jb_out_of_memory();
    }
    if (tracked)
        jb_link(b);
    b->link.size = n;
    return b + 1;
}

JB_INTERNAL void jb_release(void *p) {
    if (!p)
        return;
    JBAllocation *a = (JBAllocation *)p - 1;
    if (a->link.tracked)
        jb_unlink(a);
    a->link.allocator.release(a->link.allocator.context, a);
}

/* Detach an allocation that a long-lived object now owns. */
JB_INTERNAL void jb_untrack(void *p) {
    if (!p)
        return;
    JBAllocation *a = (JBAllocation *)p - 1;
    if (a->link.tracked) {
        jb_unlink(a);
        a->link.tracked = 0;
        a->link.previous = a->link.next = NULL;
    }
}

/* Every frame field is set before setjmp and remains unchanged afterwards.
 * Mutable cleanups live in thread-local storage, whose values remain defined
 * after longjmp. */
JB_INTERNAL void jb_frame_enter(JBErrorFrame *f, jb_status status) {
    f->previous = jb_error_frame;
    f->previous_status = jb_error_status;
    f->mark = jb_allocation_sequence;
    f->cleanup_mark = jb_cleanup_count;
    jb_error_status = status;
    jb_error_frame = f;
}

JB_INTERNAL void jb_cleanup_push(JBErrorFrame *frame, JBCleanupFn function, void *context) {
    if (!frame || frame != jb_error_frame || !function || jb_cleanup_count < frame->cleanup_mark ||
        jb_cleanup_count - frame->cleanup_mark >= JB_CLEANUP_MAX ||
        jb_cleanup_count >= JB_CLEANUP_STACK_MAX)
        die_status(JB_ERROR_INTERNAL, "invalid error cleanup registration");
    jb_cleanup_stack[jb_cleanup_count++] = (JBCleanup){function, context};
}

JB_INTERNAL void jb_cleanup_disarm(JBErrorFrame *frame, JBCleanupFn function, void *context) {
    if (!frame || frame != jb_error_frame || jb_cleanup_count == frame->cleanup_mark)
        die_status(JB_ERROR_INTERNAL, "invalid error cleanup removal");
    JBCleanup *cleanup = &jb_cleanup_stack[jb_cleanup_count - 1];
    if (cleanup->function != function || cleanup->context != context)
        die_status(JB_ERROR_INTERNAL, "error cleanups removed out of order");
    jb_cleanup_count--;
}

static void jb_cleanup_run(JBErrorFrame *frame) {
    while (jb_cleanup_count > frame->cleanup_mark) {
        JBCleanup cleanup = jb_cleanup_stack[--jb_cleanup_count];
        cleanup.function(cleanup.context);
    }
}

/* Successful return: the outermost frame hands every allocation it made to
 * its owner (caller or session). */
JB_INTERNAL void jb_frame_leave(JBErrorFrame *f) {
    if (jb_cleanup_count != f->cleanup_mark)
        die_status(JB_ERROR_INTERNAL, "armed cleanup on successful return");
    jb_error_frame = f->previous;
    jb_error_status = f->previous_status;
    if (!jb_error_frame)
        while (jb_tracked) {
            JBAllocation *a = jb_tracked;
            jb_tracked = a->link.next;
            a->link.tracked = 0;
            a->link.previous = a->link.next = NULL;
        }
}

/* Failed return, including an inner call's failure: release everything
 * allocated since the frame was entered. */
JB_INTERNAL void jb_frame_abandon(JBErrorFrame *f) {
    jb_cleanup_run(f);
    for (JBAllocation *a = jb_tracked, *next; a; a = next) {
        next = a->link.next;
        if (a->link.sequence > f->mark) {
            jb_unlink(a);
            a->link.allocator.release(a->link.allocator.context, a);
        }
    }
    jb_frame_leave(f);
}

/* Called after die() longjmps to the frame. */
JB_INTERNAL jb_status jb_frame_fail(JBErrorFrame *f) {
    jb_status status = jb_error_status;
    jb_frame_abandon(f);
    return status;
}

JB_INTERNAL size_t jb_size_add(size_t a, size_t b) {
    if (b > SIZE_MAX - a)
        die("allocation size overflow");
    return a + b;
}

JB_INTERNAL size_t jb_size_mul(size_t a, size_t b) {
    if (a && b > SIZE_MAX / a)
        die("allocation size overflow");
    return a * b;
}

JB_INTERNAL size_t jb_align_up(size_t n, size_t alignment) {
    if (!alignment || (alignment & (alignment - 1)))
        die_status(JB_ERROR_INTERNAL, "invalid arena alignment");
    return jb_size_add(n, alignment - 1) & ~(alignment - 1);
}

JB_INTERNAL void jb_arena_init(JBArena *a, size_t size) {
    const size_t alignment = 64;
    size_t allocation_size = jb_size_add(size ? size : 1, alignment - 1);
    a->allocation = xmalloc(allocation_size);
    uintptr_t p = (uintptr_t)a->allocation;
    a->base = (unsigned char *)((p + alignment - 1) & ~(uintptr_t)(alignment - 1));
    a->size = size;
    a->used = 0;
    a->peak = 0;
}

JB_INTERNAL void *jb_arena_alloc(JBArena *a, size_t count, size_t element_size, int clear) {
    const size_t alignment = 64;
    size_t start = jb_align_up(a->used, alignment);
    size_t bytes = jb_size_mul(count, element_size);
    size_t end = jb_size_add(start, bytes);
    if (end > a->size)
        die_status(JB_ERROR_INTERNAL, "inference workspace plan is too small");
    void *p = a->base + start;
    a->used = end;
    if (end > a->peak)
        a->peak = end;
    if (clear)
        memset(p, 0, bytes);
    return p;
}

JB_INTERNAL size_t jb_arena_mark(const JBArena *a) {
    return a->used;
}

JB_INTERNAL void jb_arena_reset(JBArena *a, size_t mark) {
    if (mark > a->used)
        die_status(JB_ERROR_INTERNAL, "invalid arena reset");
    a->used = mark;
}

JB_INTERNAL void jb_arena_free(JBArena *a) {
    jb_release(a->allocation);
    memset(a, 0, sizeof *a);
}

/* Reuse a grow-only arena for a new plan. Growth allocates the replacement
 * before releasing the old block, so a failed allocation leaves the arena
 * and its recorded capacity intact for later requests. */
JB_INTERNAL void jb_arena_reserve(JBArena *a, size_t *capacity, size_t required) {
    if (required > *capacity) {
        JBArena grown;
        jb_arena_init(&grown, required);
        jb_untrack(grown.allocation);
        if (a->allocation)
            jb_arena_free(a);
        *a = grown;
        *capacity = required;
    } else {
        a->size = required;
        a->used = 0;
        a->peak = 0;
    }
}

/* Bit-level finiteness tests: -ffast-math lets the compiler assume NaN and
 * infinity never occur, which can fold isfinite() and NaN comparisons away.
 * Clang goes further and marks floating-point arguments as never NaN or
 * infinite, which folds even a bit test on the argument. A volatile round
 * trip hides the value, so the bits tested are the bits actually passed. */
JB_INTERNAL int jb_finitef(float x) {
    volatile float hidden = x;
    float value = hidden;
    uint32_t u;
    memcpy(&u, &value, sizeof u);
    return (u & 0x7f800000u) != 0x7f800000u;
}

JB_INTERNAL int jb_finite(double x) {
    volatile double hidden = x;
    double value = hidden;
    uint64_t u;
    memcpy(&u, &value, sizeof u);
    return (u & 0x7ff0000000000000ull) != 0x7ff0000000000000ull;
}

/* Threads OpenMP will use for parallel regions; 1 without OpenMP. */
JB_INTERNAL int jb_threads(void) {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

JB_PRINTF(3, 4) JB_INTERNAL void jb_path(char *out, size_t cap, const char *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    int n = vsnprintf(out, cap, fmt, a);
    va_end(a);
    if (n < 0 || (size_t)n >= cap)
        die("model path too long");
}

JB_INTERNAL uint64_t now_ns(void) {
#if defined(_WIN32)
    LARGE_INTEGER counter, frequency;
    if (QueryPerformanceCounter(&counter) && QueryPerformanceFrequency(&frequency) &&
        frequency.QuadPart > 0)
        return (uint64_t)((long double)counter.QuadPart * 1000000000.0L /
                          (long double)frequency.QuadPart);
#else
    struct timespec t;
    if (!clock_gettime(CLOCK_MONOTONIC, &t))
        return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
#endif
    die_status(JB_ERROR_INTERNAL, "monotonic clock unavailable");
    return 0;
}

JB_INTERNAL void map_file(FileMap *m, const char *path) {
#if defined(_WIN32)
    LARGE_INTEGER z;
    m->hf = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING, 0, NULL);
    if (m->hf == INVALID_HANDLE_VALUE) {
        m->hf = NULL;
        die2_status(JB_ERROR_IO, "open", path);
    }
    if (!GetFileSizeEx(m->hf, &z) || z.QuadPart <= 0)
        die_status(JB_ERROR_IO, "GetFileSizeEx failed");
    m->size = (uint64_t)z.QuadPart;
    if (m->size > SIZE_MAX)
        die("model is too large for this address space");
    m->hm = CreateFileMappingA(m->hf, NULL, PAGE_READONLY, 0, 0, NULL);
    if (m->hm) {
        m->map = MapViewOfFile(m->hm, FILE_MAP_READ, 0, 0, 0);
        m->mapped = m->map != NULL;
    }
#else
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0)
        die2_status(JB_ERROR_IO, "open", path);
    if (fstat(fd, &st)) {
        close(fd);
        die2_status(JB_ERROR_IO, "open", path);
    }
    if (st.st_size <= 0 || (uintmax_t)st.st_size > SIZE_MAX) {
        close(fd);
        die_status(JB_ERROR_IO, "invalid model size");
    }
    m->size = (uint64_t)st.st_size;
    m->map = mmap(NULL, (size_t)m->size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (m->map != MAP_FAILED)
        m->mapped = 1;
    else
        m->map = NULL;
#endif
    if (!m->map) {
        m->map = xmalloc((size_t)m->size);
        FILE *f = fopen(path, "rb");
        if (!f)
            die2_status(JB_ERROR_IO, "open", path);
        size_t got = fread(m->map, 1, (size_t)m->size, f);
        fclose(f);
        if (got != (size_t)m->size)
            die_status(JB_ERROR_IO, "short read");
    }
}

JB_INTERNAL void unmap_file(FileMap *m) {
#if defined(_WIN32)
    if (m->mapped)
        UnmapViewOfFile(m->map);
    else
        jb_release(m->map);
    if (m->hm)
        CloseHandle(m->hm);
    if (m->hf)
        CloseHandle(m->hf);
#else
    if (m->mapped)
        munmap(m->map, (size_t)m->size);
    else
        jb_release(m->map);
#endif
}

JB_INTERNAL int cmp_vocab(const void *a, const void *b) {
    const Vocab *x = a, *y = b;
    size_t n = x->n < y->n ? x->n : y->n;
    int c = memcmp(x->s, y->s, n);
    return c ? c : (x->n > y->n) - (x->n < y->n);
}

/* bsearch's key for a byte span, which a Vocab could only hold by casting
 * away const. */

JB_INTERNAL int cmp_vocab_key(const void *a, const void *b) {
    const VocabKey *x = a;
    const Vocab *y = b;
    size_t n = x->n < y->n ? x->n : y->n;
    int c = memcmp(x->s, y->s, n);
    return c ? c : (x->n > y->n) - (x->n < y->n);
}

JB_INTERNAL int cmp_merge(const void *a, const void *b) {
    const Merge *x = a, *y = b;
    return x->a != y->a ? (x->a > y->a) - (x->a < y->a) : (x->b > y->b) - (x->b < y->b);
}

JB_INTERNAL void push(Tokens *t, int x) {
    if (t->n == t->cap) {
        if (t->cap > UINT32_MAX / 2)
            die("token array size overflow");
        t->cap = t->cap ? t->cap * 2 : 64;
        t->v = xrealloc(t->v, (size_t)t->cap * sizeof *t->v);
    }
    t->v[t->n++] = x;
}

JB_INTERNAL int put_utf8(uint32_t c, char *z) {
    if (c <= 0x7f) {
        z[0] = (char)c;
        return 1;
    }
    if (c <= 0x7ff) {
        z[0] = (char)(0xc0 | c >> 6);
        z[1] = (char)(0x80 | (c & 63));
        return 2;
    }
    if (c <= 0xffff) {
        z[0] = (char)(0xe0 | c >> 12);
        z[1] = (char)(0x80 | ((c >> 6) & 63));
        z[2] = (char)(0x80 | (c & 63));
        return 3;
    }
    z[0] = (char)(0xf0 | c >> 18);
    z[1] = (char)(0x80 | ((c >> 12) & 63));
    z[2] = (char)(0x80 | ((c >> 6) & 63));
    z[3] = (char)(0x80 | (c & 63));
    return 4;
}

JB_INTERNAL uint32_t next_cp(const unsigned char *s, size_t n, size_t *i) {
    size_t p = (*i)++;
    uint32_t c = s[p];
    if (c < 0x80)
        return c;
    int more = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc2 ? 1 : -1;
    if (more < 0 || p + (size_t)more >= n)
        die("invalid UTF-8");
    uint32_t v = c & (0x7f >> more);
    for (int k = 0; k < more; k++) {
        unsigned q = s[(*i)++];
        if ((q & 0xc0) != 0x80)
            die("invalid UTF-8");
        v = (v << 6) | (q & 63);
    }
    if ((more == 1 && v < 0x80) || (more == 2 && v < 0x800) || (more == 3 && v < 0x10000) ||
        v > 0x10ffff || (v >= 0xd800 && v <= 0xdfff))
        die("invalid UTF-8");
    return v;
}
