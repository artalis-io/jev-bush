/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "core/internal.h"

/* POSIX clock and file mapping; empty on Windows. */
#if !defined(_WIN32)

/* 1 with the monotonic time in *out, or 0; never fails the call. */
JB_INTERNAL int jb_clock_ns(uint64_t *out) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t))
        return 0;
    *out = (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec;
    return 1;
}

JB_INTERNAL uint64_t now_ns(void) {
    uint64_t t;
    if (jb_clock_ns(&t))
        return t;
    die_status(JB_ERROR_INTERNAL, "monotonic clock unavailable");
    return 0;
}

JB_INTERNAL void map_file(FileMap *m, const char *path) {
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
    if (!m->map)
        map_file_read(m, path);
}

JB_INTERNAL void unmap_file(FileMap *m) {
    if (m->mapped)
        munmap(m->map, (size_t)m->size);
    else
        jb_release(m->map);
}

#endif
