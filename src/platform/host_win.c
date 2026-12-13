/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "core/internal.h"

/* Windows clock and file mapping; empty elsewhere. */
#if defined(_WIN32)

/* 1 with the monotonic time in *out, or 0; never fails the call. */
JB_INTERNAL int jb_clock_ns(uint64_t *out) {
    LARGE_INTEGER counter, frequency;
    if (!QueryPerformanceCounter(&counter) || !QueryPerformanceFrequency(&frequency) ||
        frequency.QuadPart <= 0)
        return 0;
    *out =
        (uint64_t)((long double)counter.QuadPart * 1000000000.0L / (long double)frequency.QuadPart);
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
    if (!m->map)
        map_file_read(m, path);
}

JB_INTERNAL void unmap_file(FileMap *m) {
    if (m->mapped)
        UnmapViewOfFile(m->map);
    else
        jb_release(m->map);
    if (m->hm)
        CloseHandle(m->hm);
    if (m->hf)
        CloseHandle(m->hf);
}

#endif
