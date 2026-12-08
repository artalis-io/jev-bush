/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis
 * Copied from inkleberry 1354ea0 test/formal_retirement.c; shared-component candidate.
 * Private-state decision export; public poll/result entry points, unchanged core.
 * Synthetic states exhaust the independent guard domain, not provider execution. */
#include "serving_provider.h"
#include "../src/serving/core.c"

static unsigned jb_formal_rings, jb_formal_owners;

static void jb_formal_ring_free(void *context, void *pointer) {
    (void)context;
    (void)pointer;
    jb_formal_rings++;
}

static void jb_formal_owner_free(void *context, void *pointer) {
    assert(context == pointer);
    jb_formal_owners++;
}

static uint64_t jb_formal_now(void *context) {
    (void)context;
    return 1;
}

int main(void) {
    printf("{\"retirement_domain\":[0,1,2,3,4,5,6,7],"
           "\"lookup_domain\":[0,1,2,3],\"retirement\":[");
    for (unsigned state = 0; state < 8; state++) {
        jb_serving s = {0};
        jb_serving_job j = {0};
        s.jobs = &j;
        s.config.retained = 1;
        s.config.now_ns = jb_formal_now;
        s.config.allocator.release = jb_formal_ring_free;
        s.retained = (state & 1) != 0;
        atomic_init(&s.healthy, true);
        atomic_init(&s.draining, false);
        j.used = (state & 1) != 0;
        j.detached = (state & 2) != 0;
        j.phase = JB_SERVING_TERMINAL;
        j.envelope.deadline_ns = UINT64_MAX;
        j.envelope.owner = &j;
        j.envelope.release = jb_formal_owner_free;
        atomic_init(&j.done, (state & 4) != 0);
        atomic_init(&j.terminal, true);
        atomic_init(&j.read, 0);
        atomic_init(&j.written, 0);
        jb_formal_rings = jb_formal_owners = 0;
        jb_serving_poll(&s);
        printf("%s[%u,%u,%u]", state ? "," : "", state, jb_formal_rings, jb_formal_owners);
    }
    printf("],\"lookup\":[");
    for (unsigned state = 0; state < 4; state++) {
        jb_serving s = {0};
        jb_serving_job j = {0};
        s.jobs = &j;
        s.config.retained = 1;
        j.used = (state & 1) != 0;
        j.generation = 2;
        atomic_init(&j.terminal, true);
        atomic_init(&j.done, true);
        jb_serving_result result;
        jb_serving_status status =
            jb_serving_result_get(&s, (jb_serving_id){0, (state & 2) ? 2 : 1}, &result);
        printf("%s[%u,%u]", state ? "," : "", state, status == JB_SERVING_OK);
    }
    puts("]}");
    return 0;
}
