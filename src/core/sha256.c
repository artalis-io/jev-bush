/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
#include "core/internal.h"

/* SHA-256 (FIPS 180-4) over a buffer in place: full blocks are read where they
 * are and only the padded tail is copied, so hashing a mapped multi-gigabyte
 * shard needs no allocation and cannot fail. Request seeding depends on the
 * digests; the self-test checks the standard "abc" vector. */

static uint32_t dg_rotr(uint32_t x, int n) {
    return (x >> n) | (x << (32 - n));
}

static void dg_sha256_block(uint32_t h[8], const uint8_t *b) {
    static const uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    uint32_t w[64];
    for (int i = 0; i < 16; i++)
        w[i] = (uint32_t)b[4 * i] << 24 | (uint32_t)b[4 * i + 1] << 16 |
               (uint32_t)b[4 * i + 2] << 8 | b[4 * i + 3];
    for (int i = 16; i < 64; i++) {
        uint32_t a = w[i - 15], c = w[i - 2];
        w[i] = (dg_rotr(c, 17) ^ dg_rotr(c, 19) ^ (c >> 10)) + w[i - 7] +
               (dg_rotr(a, 7) ^ dg_rotr(a, 18) ^ (a >> 3)) + w[i - 16];
    }
    uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
    for (int i = 0; i < 64; i++) {
        uint32_t t1 = hh + (dg_rotr(e, 6) ^ dg_rotr(e, 11) ^ dg_rotr(e, 25)) +
                      ((e & f) ^ ((~e) & g)) + k[i] + w[i],
                 t2 = (dg_rotr(a, 2) ^ dg_rotr(a, 13) ^ dg_rotr(a, 22)) +
                      ((a & bb) ^ (a & c) ^ (bb & c));
        hh = g;
        g = f;
        f = e;
        e = d + t1;
        d = c;
        c = bb;
        bb = a;
        a = t1 + t2;
    }
    h[0] += a;
    h[1] += bb;
    h[2] += c;
    h[3] += d;
    h[4] += e;
    h[5] += f;
    h[6] += g;
    h[7] += hh;
}

JB_INTERNAL void dg_sha256(const uint8_t *p, size_t n, uint8_t out[32]) {
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    size_t off = 0;
    for (; n - off >= 64; off += 64)
        dg_sha256_block(h, p + off);
    /* The remaining 0..63 bytes, the 0x80 marker and the 64-bit bit length
     * fill one block, or two when fewer than 9 bytes are left free. */
    uint8_t tail[128] = {0};
    size_t rest = n - off, blocks = rest + 9 <= 64 ? 1 : 2;
    if (rest)
        memcpy(tail, p + off, rest);
    tail[rest] = 0x80;
    uint64_t bits = (uint64_t)n * 8;
    for (int i = 0; i < 8; i++)
        tail[blocks * 64 - 1 - (size_t)i] = (uint8_t)(bits >> (8 * i));
    for (size_t b = 0; b < blocks; b++)
        dg_sha256_block(h, tail + 64 * b);
    for (int i = 0; i < 8; i++)
        for (int q = 0; q < 4; q++)
            out[i * 4 + q] = (uint8_t)(h[i] >> (24 - 8 * q));
}

/* Whether a digest equals 64 lowercase hex digits. */
JB_INTERNAL int dg_sha256_matches(const uint8_t digest[32], const char *hex) {
    static const char digits[] = "0123456789abcdef";
    if (!hex || strlen(hex) != 64)
        return 0;
    for (int i = 0; i < 32; i++)
        if (hex[2 * i] != digits[digest[i] >> 4] || hex[2 * i + 1] != digits[digest[i] & 15])
            return 0;
    return 1;
}
