/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 23eecb5 apps/serve/serve_options.c; shared-component candidate.
 * Adapted: JB_SERVE_* knobs; per-shard weight hashes; the device and CUDA math
 * mode instead of GPU profiles (the one-UUID rule is Inkleberry's); no policy knobs. */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE
#endif
#define _POSIX_C_SOURCE 200809L
#include "serve_options.h"
#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

extern char **environ;

void jb_serve_options_defaults(jb_serve_options *o) {
    memset(o, 0, sizeof *o);
    o->model_name = "diffusiongemma-26b";
    o->port = 8080;
    o->connections = 64;
    o->retained = 16;
    o->queued = 8;
    o->per_principal = 8;
    o->queue_ms = 30000;
    o->deadline_ms = 120000;
    o->stall_ms = 5000;
    o->shutdown_ms = 30000;
    o->max_questions = 256;
    o->gpu_margin_mib = 2048;
}

static int jb_serve_option_error(const char *name) {
    fprintf(stderr, "Invalid or missing service configuration: %s\n", name);
    return -1;
}

static int jb_serve_option_number(const char *name, uint32_t *out, uint32_t maximum) {
    const char *s = getenv(name);
    if (!s)
        return 0;
    uint32_t value = 0;
    if (!*s)
        return jb_serve_option_error(name);
    for (; *s; s++) {
        if (*s < '0' || *s > '9' || value > maximum / 10 ||
            (value == maximum / 10 && (uint32_t)(*s - '0') > maximum % 10))
            return jb_serve_option_error(name);
        value = value * 10 + (uint32_t)(*s - '0');
    }
    if (!value)
        return jb_serve_option_error(name);
    *out = value;
    return 0;
}

static int jb_serve_option_hex(const char *s, size_t n) {
    if (n != 64)
        return 0;
    for (unsigned i = 0; i < 64; i++)
        if (!((s[i] >= '0' && s[i] <= '9') || (s[i] >= 'a' && s[i] <= 'f')))
            return 0;
    return 1;
}

/* JB_TOKENIZER_SHA256 and JB_WEIGHTS_SHA256 (one digest per shard, in shard
 * order, separated by commas). */
int jb_serve_options_hashes(jb_serve_options *o, int required) {
    const char *tokenizer = getenv("JB_TOKENIZER_SHA256"), *weights = getenv("JB_WEIGHTS_SHA256");
    if (!tokenizer && !weights && !required)
        return 0;
    if (!tokenizer || !jb_serve_option_hex(tokenizer, strlen(tokenizer)))
        return jb_serve_option_error("JB_TOKENIZER_SHA256");
    size_t n = weights ? strlen(weights) : 0;
    if (!n || n >= sizeof o->hashes)
        return jb_serve_option_error("JB_WEIGHTS_SHA256");
    memcpy(o->hashes, weights, n + 1);
    o->tokenizer_sha256 = tokenizer;
    o->shards = 0;
    for (char *p = o->hashes;;) {
        char *end = strchr(p, ',');
        if (end)
            *end = 0;
        if (o->shards == JB_SERVE_MAX_SHARDS || !jb_serve_option_hex(p, strlen(p)))
            return jb_serve_option_error("JB_WEIGHTS_SHA256");
        o->shard_sha256[o->shards++] = p;
        if (!end)
            break;
        p = end + 1;
    }
    return 0;
}

static int jb_serve_option_regular(const char *path) {
    struct stat st;
    return path && path[0] == '/' && !stat(path, &st) && S_ISREG(st.st_mode) && st.st_size > 0 &&
           !access(path, R_OK);
}

static int jb_serve_option_key(jb_serve_options *o) {
    const char *path = getenv("JB_API_KEY_FILE");
    char credential_path[4096];
    if (!path) {
        const char *directory = getenv("CREDENTIALS_DIRECTORY");
        if (directory && directory[0] == '/') {
            int n = snprintf(credential_path, sizeof credential_path, "%s/api-key", directory);
            if (n > 0 && (size_t)n < sizeof credential_path)
                path = credential_path;
        }
    }
    if (!path || path[0] != '/' || getenv("JB_API_KEY"))
        return jb_serve_option_error(
            "JB_API_KEY_FILE (use a private file, not an environment key)");
    int fd = open(path, O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
    if (fd < 0)
        return jb_serve_option_error("JB_API_KEY_FILE");
    struct stat st;
    int valid = !fstat(fd, &st) && S_ISREG(st.st_mode) && !(st.st_mode & 077) &&
                (st.st_uid == geteuid() || st.st_uid == 0) && st.st_size > 0 && st.st_size <= 257;
    char key[258];
    size_t used = 0;
    while (valid && used < sizeof key) {
        ssize_t n = read(fd, key + used, sizeof key - used);
        if (n < 0 && errno == EINTR)
            continue;
        if (n < 0) {
            valid = 0;
            break;
        }
        if (!n)
            break;
        used += (size_t)n;
    }
    close(fd);
    if (used && key[used - 1] == '\n')
        used--;
    if (!valid || !used || used > 256)
        return jb_serve_option_error("JB_API_KEY_FILE");
    for (size_t i = 0; i < used; i++)
        if ((unsigned char)key[i] < 33 || (unsigned char)key[i] > 126)
            return jb_serve_option_error("JB_API_KEY_FILE");
    memcpy(o->credential, key, used);
    o->credential[used] = 0;
    o->key = o->credential;
    return 0;
}

/* JB_SERVE_DEVICE, JB_SERVE_CUDA_MATH and, for cuda, CUDA_VISIBLE_DEVICES as
 * exactly one GPU UUID. jb-serve and the library share CFLAGS, so this
 * translation unit's math mode is the build's; the worker checks the loaded
 * model's mode as well. */
int jb_serve_options_device(jb_serve_options *o, int accelerator) {
    const char *device = getenv("JB_SERVE_DEVICE"), *math = getenv("JB_SERVE_CUDA_MATH");
    if (device && strcmp(device, "cpu") && strcmp(device, "cuda"))
        return jb_serve_option_error("JB_SERVE_DEVICE (cpu or cuda)");
    o->cuda = device && !strcmp(device, "cuda");
    o->device_set = device != NULL;
    if (math && (!o->cuda || (strcmp(math, "strict") && strcmp(math, "fast"))))
        return jb_serve_option_error(
            "JB_SERVE_CUDA_MATH (strict or fast, with JB_SERVE_DEVICE=cuda)");
    o->fast_math = math && !strcmp(math, "fast");
#if defined(__FAST_MATH__)
    const unsigned built_fast = 1;
#else
    const unsigned built_fast = 0;
#endif
    if (o->cuda && o->fast_math != built_fast)
        return jb_serve_option_error(built_fast
                                         ? "JB_SERVE_CUDA_MATH (this build is fast: set fast)"
                                         : "JB_SERVE_CUDA_MATH (this build is strict)");
    if (getenv("JB_SERVE_GPU_MARGIN_MIB") && !o->cuda)
        return jb_serve_option_error("JB_SERVE_GPU_MARGIN_MIB (with JB_SERVE_DEVICE=cuda)");
    if (jb_serve_option_number("JB_SERVE_GPU_MARGIN_MIB", &o->gpu_margin_mib, 1048576))
        return -1;
    if (!o->cuda)
        return 0;
    if (!accelerator)
        return jb_serve_option_error("JB_SERVE_DEVICE=cuda (this build has no CUDA)");
    const char *gpu = getenv("CUDA_VISIBLE_DEVICES");
    if (!gpu || strlen(gpu) != 40 || strncmp(gpu, "GPU-", 4))
        return jb_serve_option_error("CUDA_VISIBLE_DEVICES (one UUID)");
    for (unsigned i = 4; i < 40; i++) {
        int separator = i == 12 || i == 17 || i == 22 || i == 27;
        if (separator ? gpu[i] != '-'
                      : !((gpu[i] >= '0' && gpu[i] <= '9') || (gpu[i] >= 'a' && gpu[i] <= 'f')))
            return jb_serve_option_error("CUDA_VISIBLE_DEVICES (one UUID)");
    }
    memcpy(o->gpu_uuid, gpu, 41);
    return 0;
}

int jb_serve_options_environment(jb_serve_options *o, int accelerator) {
    static const char *const names[] = {"MODEL",         "MODEL_NAME",     "PORT",
                                        "CONNECTIONS",   "RETAINED",       "QUEUED",
                                        "PER_PRINCIPAL", "QUEUE_MS",       "DEADLINE_MS",
                                        "STALL_MS",      "SHUTDOWN_MS",    "BUILD_ID",
                                        "PREFIX_CACHE",  "MAX_QUESTIONS",  "DEVICE",
                                        "CUDA_MATH",     "GPU_MARGIN_MIB", NULL};
    const char prefix[] = "JB_SERVE_";
    for (char **entry = environ; *entry; entry++) {
        if (strncmp(*entry, prefix, sizeof prefix - 1))
            continue;
        const char *name = *entry + sizeof prefix - 1;
        int known = 0;
        for (unsigned i = 0; names[i]; i++)
            if (!strncmp(name, names[i], strlen(names[i])) && name[strlen(names[i])] == '=')
                known = 1;
        if (!known)
            return jb_serve_option_error("unknown JB_SERVE_ field");
    }
    o->build_id = getenv("JB_SERVE_BUILD_ID");
    if (o->build_id) {
        size_t n = strnlen(o->build_id, 65);
        if (!n || n == 65)
            return jb_serve_option_error("JB_SERVE_BUILD_ID");
        for (size_t i = 0; i < n; i++) {
            char c = o->build_id[i];
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                  c == '-' || c == '_' || c == '.'))
                return jb_serve_option_error("JB_SERVE_BUILD_ID");
        }
    }
    const char *name = getenv("JB_SERVE_MODEL_NAME");
    if (name) {
        size_t n = strnlen(name, 128);
        if (!n || n == 128)
            return jb_serve_option_error("JB_SERVE_MODEL_NAME");
        for (size_t i = 0; i < n; i++) {
            char c = name[i];
            if (!((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                  c == '-' || c == '_' || c == '.'))
                return jb_serve_option_error("JB_SERVE_MODEL_NAME");
        }
        o->model_name = name;
    }
    const char *cache = getenv("JB_SERVE_PREFIX_CACHE");
    if (cache && strcmp(cache, "0") && strcmp(cache, "1"))
        return jb_serve_option_error("JB_SERVE_PREFIX_CACHE");
    o->prefix_cache = cache && !strcmp(cache, "1");
    o->model = getenv("JB_SERVE_MODEL");
    if (jb_serve_options_hashes(o, 1) || !o->model || o->model[0] != '/')
        return jb_serve_option_error("JB_SERVE_MODEL / artifact hashes");
    char path[4096];
    int n = snprintf(path, sizeof path, "%s/tokenizer.json", o->model);
    if (n < 0 || (size_t)n >= sizeof path || !jb_serve_option_regular(path))
        return jb_serve_option_error("JB_SERVE_MODEL files");
    if (jb_serve_options_device(o, accelerator) || jb_serve_option_key(o) ||
        jb_serve_option_number("JB_SERVE_PORT", &o->port, 65535) ||
        jb_serve_option_number("JB_SERVE_CONNECTIONS", &o->connections, 1024) ||
        jb_serve_option_number("JB_SERVE_RETAINED", &o->retained, 1024) ||
        jb_serve_option_number("JB_SERVE_QUEUED", &o->queued, 1024) ||
        jb_serve_option_number("JB_SERVE_PER_PRINCIPAL", &o->per_principal, 1024) ||
        jb_serve_option_number("JB_SERVE_QUEUE_MS", &o->queue_ms, 600000) ||
        jb_serve_option_number("JB_SERVE_DEADLINE_MS", &o->deadline_ms, 3600000) ||
        jb_serve_option_number("JB_SERVE_STALL_MS", &o->stall_ms, 600000) ||
        jb_serve_option_number("JB_SERVE_SHUTDOWN_MS", &o->shutdown_ms, 60000) ||
        jb_serve_option_number("JB_SERVE_MAX_QUESTIONS", &o->max_questions, 1024))
        return -1;
    if (o->queued > o->retained || o->per_principal > o->retained || o->queue_ms > o->deadline_ms)
        return jb_serve_option_error("capacity/deadline relationship");
    if (o->prefix_cache && !o->key)
        return jb_serve_option_error("prefix cache requires credentials");
    const char *watchdog = getenv("WATCHDOG_USEC");
    if (watchdog) {
        /* systemd's value is 64-bit microseconds; any watchdog longer than
         * about 71 minutes overflowed the 32-bit option parser. */
        uint64_t usec = 0;
        const char *s = watchdog;
        if (!*s)
            return jb_serve_option_error("WATCHDOG_USEC");
        for (; *s; s++) {
            if (*s < '0' || *s > '9' || usec > (UINT64_MAX / 1000 - 9) / 10)
                return jb_serve_option_error("WATCHDOG_USEC");
            usec = usec * 10 + (uint64_t)(*s - '0');
        }
        if (!usec)
            return jb_serve_option_error("WATCHDOG_USEC");
        o->watchdog_ns = usec * 1000 / 2;
    }
    return 0;
}

int jb_serve_notify(const char *message) {
    const char *path = getenv("NOTIFY_SOCKET");
    if (!path)
        return 0;
    struct sockaddr_un address;
    memset(&address, 0, sizeof address);
    address.sun_family = AF_UNIX;
    size_t n = strlen(path);
    if (!n || n >= sizeof address.sun_path || (path[0] != '/' && path[0] != '@'))
        return -1;
    memcpy(address.sun_path, path, n + 1);
    if (path[0] == '@')
        address.sun_path[0] = 0;
    int fd = socket(AF_UNIX, SOCK_DGRAM, 0);
    if (fd < 0)
        return -1;
    int flags = fcntl(fd, F_GETFL);
    int result = -1;
    if (flags >= 0 && !fcntl(fd, F_SETFL, flags | O_NONBLOCK) && !fcntl(fd, F_SETFD, FD_CLOEXEC)) {
        socklen_t bytes =
            (socklen_t)(offsetof(struct sockaddr_un, sun_path) + n + (path[0] == '@' ? 0 : 1));
        ssize_t sent = sendto(fd, message, strlen(message), 0, (struct sockaddr *)&address, bytes);
        result = sent == (ssize_t)strlen(message) ? 0 : -1;
    }
    close(fd);
    return result;
}
