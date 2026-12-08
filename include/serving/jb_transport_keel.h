/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Copied from inkleberry 23eecb5 include/serving/ifn_transport_keel.h; shared-component candidate.
 */
#ifndef JB_TRANSPORT_KEEL_H
#define JB_TRANSPORT_KEEL_H
#include <serving/jb_transport.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Composition-root factory only. All runtime interactions use the generic table. */
const jb_transport_api_v1 *jb_transport_keel_api(void);
#ifdef __cplusplus
}
#endif
#endif
