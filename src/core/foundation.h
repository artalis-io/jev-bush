/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_CORE_FOUNDATION_H
#define JB_CORE_FOUNDATION_H
/*
 * Jev Bush -- bounded decisions with DiffusionGemma, on CPUs and, bit for
 * bit the same, on CUDA.
 *
 * Build: cc -O3 -march=native -ffast-math -std=c11 -Wall -Wextra
 *        -pedantic -fopenmp dist/jb.c -lm -o jb
 * The engine reads the exact public DiffusionGemma safetensors layout directly.
 */
#define _POSIX_C_SOURCE 200809L
#if defined(__MINGW32__) && !defined(__USE_MINGW_SETJMP_NON_SEH)
/* MinGW's default setjmp makes longjmp unwind through SEH, which crashes in
 * optimized builds; errors here only need a plain register restore. */
#define __USE_MINGW_SETJMP_NON_SEH
#endif
#include <ctype.h>
#include <float.h>
#include <limits.h>
#include <locale.h>
#include <math.h>
#include <setjmp.h>
#include <stdarg.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "jb.h"

/* Private header: include only through core/internal.h, which orders the
 * module headers. JB_INTERNAL marks declarations shared between translation
 * units; the amalgamation turns it back into static. */

#ifndef JB_AMALGAMATION
/* PE/COFF has no hidden visibility: symbols are internal unless exported. */
#if (defined(__GNUC__) || defined(__clang__)) && !defined(_WIN32)
#define JB_INTERNAL __attribute__((visibility("hidden")))
#else
#define JB_INTERNAL
#endif
/* The modular build cannot see that die() and its wrappers never return, as
 * the single translation unit can; say so. The amalgamation drops the marker,
 * keeping its codegen identical to the former single-file source. */
#define JB_NORETURN _Noreturn
#endif

/* Evaluate floating-point expressions as written, never fusing a multiply
 * and an add. GCC does this in ISO C mode (-std=c11); clang fuses within a
 * statement unless told not to. The reference kernels' rounding, which the
 * NEON tier reproduces bit for bit, depends on it. Explicit FMA intrinsics
 * are unaffected. */
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

/* GCC and clang build x86 ISA variants as function-level multiversions, so a
 * single baseline binary safely selects scalar, AVX2 or AVX-512 at runtime.
 * MSVC emits the variants enabled by /arch and still checks the host before
 * selecting one. -DJB_SCALAR remains the portable oracle;
 * -DJB_AVX2_ONLY builds the AVX2 tier without AVX-512 variants. */
#if defined(JB_SCALAR)
#define JB_TARGET_AVX2
#define JB_TARGET_AVX512
#elif (defined(__x86_64__) || defined(__i386__)) && (defined(__GNUC__) || defined(__clang__))
#define JB_HAVE_AVX2 1
#if !defined(JB_AVX2_ONLY)
#define JB_HAVE_AVX512 1
#endif
#define JB_TARGET_AVX2 __attribute__((target("avx2,fma")))
#if !defined(JB_AVX2_ONLY)
#define JB_TARGET_AVX512 __attribute__((target("avx2,fma,avx512f,avx512dq,avx512bw")))
#else
#define JB_TARGET_AVX512
#endif
#include <immintrin.h>
#elif defined(_MSC_VER) && defined(_M_X64) && defined(__AVX2__)
#define JB_HAVE_AVX2 1
#define JB_TARGET_AVX2
#define JB_TARGET_AVX512
#include <intrin.h>
#include <immintrin.h>
#elif defined(__aarch64__) && defined(__ARM_NEON) && !defined(__AARCH64EB__)
/* Little-endian only: the kernels load BF16 bytes in little-endian order. */
#define JB_NEON 1
#include <arm_neon.h>
#define JB_TARGET_AVX2
#define JB_TARGET_AVX512
#else
#define JB_TARGET_AVX2
#define JB_TARGET_AVX512
#endif
#ifdef _OPENMP
/* Parallel loops declare a signed index before the loop, each in its own
 * block: MSVC implements OpenMP 2.0, which requires that form. */
#include <omp.h>
#endif

#if defined(_WIN32)
#include <fcntl.h>
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

/* Lets GCC and clang check the arguments of printf-style helpers. MinGW's
 * C runtime takes the C99 formats, which plain printf there would not. */
#if defined(__MINGW32__)
#define JB_PRINTF(f, a) __attribute__((format(gnu_printf, f, a)))
#elif defined(__GNUC__) || defined(__clang__)
#define JB_PRINTF(f, a) __attribute__((format(printf, f, a)))
#else
#define JB_PRINTF(f, a)
#endif

#define JB_VERSION "0.7.0"
#define JB_MAX_CTX 4096
#define JB_MAX_CAND 255
#define JB_MAX_JSON (64u * 1024u * 1024u)
#define JB_MAX_DEPTH 256
/* Each microbatch document holds its own copy of the shared prefix K/V.
 * Groups whose K/V would exceed this many bytes run sequentially. */
#ifndef JB_MICROBATCH_KV_LIMIT
#define JB_MICROBATCH_KV_LIMIT (4ull << 30)
#endif

#define DG_H 2816
#define DG_L 30
#define DG_HEADS 16
#define DG_VOCAB 262144
#define DG_DENSE 2112
#define DG_MOE 704
#define DG_TOPK 8
#define DG_EXPERTS 128
#define DG_EXPERT_PAIR (2 * DG_MOE)
#define DG_FULL_EVERY 6
#define DG_FULL_HEAD_DIM 512
#define DG_LOCAL_HEAD_DIM 256
#define DG_FULL_KV_HEADS 2
#define DG_LOCAL_KV_HEADS 8
#define DG_FULL_ROPE_DIM 64
#define DG_LOCAL_WINDOW 1024
#define DG_CHOICE_LABELS 128
#define DG_MAX_QUESTIONS 1024
/* The automatic reread test scores every answer slot in one pass, which is
 * limited to 128 slots; explicit samples have no such limit. */
#define DG_AUTO_READ_MAX_QUESTIONS 128
#define DG_MAX_SCORE 10
#define DG_CANVAS_TOKENS 64
#define DG_CANVAS_ALIGN 16
#define DG_CANVAS_GROUP 8
#define DG_CANVAS_MASK_TOKEN 106

#if defined(__FAST_MATH__)
#define JB_MATH_MODE "fast"
#define JB_STRICT_MATH 0
#else
#define JB_MATH_MODE "strict"
#define JB_STRICT_MATH 1
#endif

/* A strict build is canonical only with IEEE arithmetic as written. Partial
 * unsafe-math flags leave __FAST_MATH__ undefined but still reassociate,
 * approximate or drop signed zeros; refuse them. */
#if JB_STRICT_MATH &&                                                                              \
    (defined(__ASSOCIATIVE_MATH__) || defined(__RECIPROCAL_MATH__) ||                              \
     defined(__NO_SIGNED_ZEROS__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__))
#error                                                                                             \
    "strict builds need IEEE arithmetic: drop -fassociative-math, -freciprocal-math, -fno-signed-zeros and -ffinite-math-only, or build the fast tier with -ffast-math"
#endif

/* GCC ignores #pragma STDC FP_CONTRACT and in GNU mode (its default) fuses
 * multiply-adds; ISO mode (-std=c11) keeps them apart. A GNU-mode build that
 * passes -ffp-contract=off says so with -DJB_FP_CONTRACT_OFF. */
#if JB_STRICT_MATH && defined(__GNUC__) && !defined(__clang__) && !defined(__STRICT_ANSI__) &&     \
    !defined(JB_FP_CONTRACT_OFF)
#error "strict GCC builds need -std=c11, or -ffp-contract=off with -DJB_FP_CONTRACT_OFF"
#endif

#ifdef JB_PROFILE
typedef struct {
    uint64_t layers, attention, attention_qkv, attention_prepare;
    uint64_t attention_kv, attention_core, attention_output;
    uint64_t dense, router, experts, ff_other, embedding, final_norm, kv_free;
    uint64_t moe_input_qdq, moe_gated;
    uint64_t moe_hidden_qdq, moe_down;
    uint64_t prompt_tokens, system_tokens, state_tokens;
    uint64_t omp_regions, alloc_calls, hot_alloc_calls, alloc_ns;
    int hot;
} JBProfile;

/* A request's counters live in its session's workspace. This points at the
 * running request's counters, or is NULL (kernel self-tests, benchmarks),
 * for code that has no session in scope: allocators and kernels. */
#ifndef JB_AMALGAMATION
extern JB_INTERNAL _Thread_local JBProfile *jb_profile_active;
#endif
/* Profiling never fails a call, destructors included: a clock failure
 * reads as 0. */
JB_INTERNAL uint64_t jb_profile_ns(void);
#define JB_TICK(name) uint64_t name = jb_profile_ns()
#define JB_TO(field, name)                                                                         \
    (jb_profile_active ? (void)(jb_profile_active->field += jb_profile_ns() - (name)) : (void)0)
#define JB_OMP() (jb_profile_active ? (void)jb_profile_active->omp_regions++ : (void)0)
#else
#define JB_TICK(name)
#define JB_TO(field, name)
#define JB_OMP()
#endif

typedef struct {
    int id;
    char *s;
    uint32_t n;
} Vocab;

typedef struct {
    uint32_t a, b, rank;
} Merge;

typedef struct {
    uint8_t *map;
    uint64_t size;
    int mapped;
#if defined(_WIN32)
    HANDLE hf, hm;
#endif
} FileMap;

typedef struct {
    int *v;
    uint32_t n, cap;
} Tokens;

typedef struct {
    void *allocation;
    unsigned char *base;
    size_t size, used, peak;
} JBArena;

/* Error handling and allocation ownership.
 *
 * A public API call enters an error frame, and die() longjmps back to it.
 * Every allocation made on a thread while it has a frame is linked into that
 * thread's tracked list, so a failed call releases everything it allocated
 * since entering its frame, however deep the failure. When the outermost
 * call succeeds, its allocations stop being tracked: results then belong to
 * the caller and session state to the session. Storage installed into a
 * long-lived object partway through a call (session arenas, the prefix
 * cache) is detached with jb_untrack() so a later failure cannot free it.
 * Tracked allocations are released only by the thread that made them; OpenMP
 * workers allocate untracked. Every fallible public entry crosses a frame,
 * the CLI installs one root frame, and destructors are non-failing. CI checks
 * those call-graph invariants as well as every OpenMP region. Reaching die()
 * without a frame therefore means an internal call-contract violation. */
/* max_align_t is missing from MSVC's C mode; align the header for the
 * strictest standard types instead so every allocation stays aligned. */
typedef union {
    long double ld;
    long long ll;
    double d;
    void *p;
    void (*f)(void);
} JBMaxAlign;

typedef union JBAllocation {
    struct {
        union JBAllocation *previous, *next;
        jb_allocator allocator;
        size_t size;
        uint64_t sequence;
        int tracked;
    } link;

    JBMaxAlign align;
} JBAllocation;

typedef void (*JBCleanupFn)(void *context);

typedef struct {
    JBCleanupFn function;
    void *context;
} JBCleanup;

#define JB_CLEANUP_MAX 16
#define JB_CLEANUP_STACK_MAX 64

typedef struct JBErrorFrame {
    jmp_buf jump;
    struct JBErrorFrame *previous;
    uint64_t mark;
    jb_status previous_status;
    unsigned cleanup_mark;
    /* Active OpenMP levels when the frame was entered: a host may call the
     * library from inside its own parallel region. */
    int parallel_level;
    /* Entered from inside an allocator callback: a separate call that owns
     * only its own allocations; the caller's tracked list waits here. */
    int isolated;
    unsigned saved_allocator_depth;
    void *saved_tracked;
} JBErrorFrame;

typedef struct {
    const char *s;
    uint32_t n;
} VocabKey;

#define JB_ERROR_MESSAGE_BYTES 256

#ifndef JB_AMALGAMATION
extern JB_INTERNAL _Thread_local char jb_error_message[JB_ERROR_MESSAGE_BYTES];
extern JB_INTERNAL _Thread_local const jb_allocator *jb_active_allocator;
extern JB_INTERNAL const jb_allocator jb_system_allocator;
#endif

JB_INTERNAL JB_NORETURN void die(const char *s);
JB_INTERNAL JB_NORETURN void die2(const char *a, const char *b);
JB_INTERNAL JB_NORETURN void die_status(jb_status status, const char *message);
JB_INTERNAL JB_NORETURN void die2_status(jb_status status, const char *a, const char *b);
#if (!defined(JB_NO_MAIN))
JB_INTERNAL void flush_output(void);
#endif
JB_INTERNAL JB_NORETURN void jb_out_of_memory(void);
JB_INTERNAL void *jb_try_allocate(size_t n, int clear);
JB_INTERNAL void *xmalloc(size_t n);
JB_INTERNAL void *xcalloc(size_t n, size_t z);
JB_INTERNAL char *xstrdup(const char *s);
JB_INTERNAL void *xrealloc(void *p, size_t n);
JB_INTERNAL void jb_release(void *p);
JB_INTERNAL void jb_untrack(void *p);
JB_INTERNAL void jb_frame_enter(JBErrorFrame *f, jb_status status);
JB_INTERNAL void jb_cleanup_push(JBErrorFrame *frame, JBCleanupFn function, void *context);
JB_INTERNAL void jb_cleanup_disarm(JBErrorFrame *frame, JBCleanupFn function, void *context);
JB_INTERNAL void jb_frame_leave(JBErrorFrame *f);
JB_INTERNAL void jb_frame_abandon(JBErrorFrame *f);
JB_INTERNAL jb_status jb_failure_status(void);
JB_INTERNAL jb_status jb_frame_fail(JBErrorFrame *f);
JB_INTERNAL size_t jb_size_add(size_t a, size_t b);
JB_INTERNAL size_t jb_size_mul(size_t a, size_t b);
JB_INTERNAL size_t jb_align_up(size_t n, size_t alignment);
JB_INTERNAL void jb_arena_init(JBArena *a, size_t size);
JB_INTERNAL void *jb_arena_alloc(JBArena *a, size_t count, size_t element_size, int clear);
JB_INTERNAL size_t jb_arena_mark(const JBArena *a);
JB_INTERNAL void jb_arena_reset(JBArena *a, size_t mark);
JB_INTERNAL void jb_arena_free(JBArena *a);
JB_INTERNAL void jb_arena_reserve(JBArena *a, size_t *capacity, size_t required);
JB_INTERNAL int jb_finitef(float x);
JB_INTERNAL int jb_finite(double x);
JB_INTERNAL int jb_threads(void);
JB_PRINTF(3, 4) JB_INTERNAL void jb_path(char *out, size_t cap, const char *fmt, ...);
JB_INTERNAL void map_file_read(FileMap *m, const char *path);
JB_INTERNAL int cmp_vocab(const void *a, const void *b);
JB_INTERNAL int cmp_vocab_key(const void *a, const void *b);
JB_INTERNAL int cmp_merge(const void *a, const void *b);
JB_INTERNAL void push(Tokens *t, int x);
JB_INTERNAL uint32_t next_cp(const unsigned char *s, size_t n, size_t *i);

#endif
