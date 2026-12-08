/* SPDX-License-Identifier: Apache-2.0; Copyright (c) 2026 Artalis */
/* Print SHA-256 digests of deterministic buffers for test/sha256.py, which
 * compares them with Python's hashlib. Lengths 0..300 cross every padding
 * boundary; the last buffer spans many blocks. */
#define JB_NO_MAIN
#include "../dist/jb.c"

static void print_digest(size_t n, const uint8_t *p) {
    uint8_t digest[32];
    dg_sha256(p, n, digest);
    printf("%zu ", n);
    for (int i = 0; i < 32; i++)
        printf("%02x", digest[i]);
    putchar('\n');
}

int main(void) {
    enum { LARGE = 1 << 20 };

    static uint8_t buffer[LARGE];
    for (size_t i = 0; i < LARGE; i++)
        buffer[i] = (uint8_t)(i * 131u + (i >> 8));
    for (size_t n = 0; n <= 300; n++)
        print_digest(n, buffer);
    print_digest(LARGE, buffer);
    uint8_t digest[32];
    dg_sha256((const uint8_t *)"abc", 3, digest);
    if (!dg_sha256_matches(digest,
                           "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") ||
        dg_sha256_matches(digest,
                          "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD") ||
        dg_sha256_matches(digest, "ba78") || dg_sha256_matches(digest, NULL))
        return 1;
    return 0;
}
