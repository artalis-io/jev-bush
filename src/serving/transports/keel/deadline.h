/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 23eecb5 src/serving/transports/keel/deadline.h; shared-component
 * candidate. */
#ifndef JB_KEEL_DEADLINE_H
#define JB_KEEL_DEADLINE_H
#include <stdbool.h>
#include <stdint.h>

/* Sample after recording the request's nanosecond start. Integer milliseconds
 * truncate a fractional tick: one extra tick makes the transport cutoff strictly
 * later than the same-duration serving deadline. This is a safety cutoff, not
 * permission to extend the serving budget. Refuse unrepresentable deadlines. */
static inline bool jb_keel_deadline_after(uint64_t now_ms, uint32_t timeout_ms,
                                          uint64_t *deadline_ms) {
    if (!deadline_ms)
        return false;
    *deadline_ms = 0;
    uint64_t extra = (uint64_t)timeout_ms + 1;
    if (!timeout_ms || now_ms > UINT64_MAX - extra)
        return false;
    *deadline_ms = now_ms + extra;
    return true;
}
#endif
