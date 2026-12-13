/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#ifndef JB_PLATFORM_HOST_H
#define JB_PLATFORM_HOST_H

/* Private header: include only through core/internal.h, which orders the
 * module headers. JB_INTERNAL marks declarations shared between translation
 * units; the amalgamation turns it back into static. */

/* Implemented in host_posix.c or host_win.c. The monotonic clock in
 * nanoseconds; die()s if none is available. */
JB_INTERNAL int jb_clock_ns(uint64_t *out);
JB_INTERNAL uint64_t now_ns(void);
/* Maps a file read-only, or reads it into owned memory when mapping fails.
 * The file must stay unchanged while mapped. */
JB_INTERNAL void map_file(FileMap *m, const char *path);
JB_INTERNAL void unmap_file(FileMap *m);

#endif
