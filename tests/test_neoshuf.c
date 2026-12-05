/*
 * Exhaustive differential test suite for neoshuf across all supported CPU tiers.
 * Compares against both scalar reference and optional kcb reference (-DHAVE_KCB_REF).
 *
 * SPDX-License-Identifier: MIT
 */
#include "neoshuf.h"
#include "../src/neoshuf_internal.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef HAVE_KCB_REF
int bitshuf_encode_block(char *restrict out, const char *restrict in,
                         char *restrict scratch, size_t size, size_t elem_size);
int bitshuf_decode_block(char *restrict out, const char *restrict in,
                         char *restrict scratch, size_t size, size_t elem_size);
#endif

static uint64_t xorshift64(uint64_t *s) {
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static void fill_pattern(uint8_t *buf, size_t bytes, int kind, uint64_t seed) {
    uint64_t rng = seed ? seed : 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < bytes; i++) {
        switch (kind) {
            case 0: buf[i] = (uint8_t)xorshift64(&rng); break;
            case 1: buf[i] = (uint8_t)((i * 37u + 11u) & 0xffu); break;
            case 2: buf[i] = (i & 3u) == 0 ? (uint8_t)(i >> 2) : 0; break;
            default: buf[i] = (i % 7u == 0) ? 0xffu : 0x00u; break;
        }
    }
}

#define GUARD_BYTES 64

static int check_guard(const uint8_t *raw, size_t len, uint8_t canary, const char *what) {
    for (size_t i = 0; i < GUARD_BYTES; i++) {
        if (raw[i] != canary || raw[GUARD_BYTES + len + i] != canary) {
            fprintf(stderr, "FAIL: buffer guard overrun (%s)\n", what);
            return 1;
        }
    }
    return 0;
}

static int find_scalar_tier(void) {
    int n = neoshuf_tier_count();
    for (int t = 0; t < n; t++) {
        if (strcmp(neoshuf_tier_name(t), "scalar") == 0)
            return t;
    }
    return -1;
}

static int run_tier_case(int tier, int scalar_tier, size_t size, size_t es, int pat,
                         size_t *checks) {
    const size_t bytes = size * es;
    uint8_t *in_raw   = (uint8_t *)malloc(bytes + 2 * GUARD_BYTES);
    uint8_t *out_raw  = (uint8_t *)malloc(bytes + 2 * GUARD_BYTES);
    uint8_t *dec_raw  = (uint8_t *)malloc(bytes + 2 * GUARD_BYTES);
    uint8_t *ref_out  = (uint8_t *)malloc(bytes + 1);
    uint8_t *scr_raw  = (uint8_t *)malloc(bytes + 2 * GUARD_BYTES);
    if (!in_raw || !out_raw || !dec_raw || !ref_out || !scr_raw) {
        fprintf(stderr, "OOM\n");
        return 1;
    }
    memset(in_raw,  0xA1, bytes + 2 * GUARD_BYTES);
    memset(out_raw, 0xB2, bytes + 2 * GUARD_BYTES);
    memset(dec_raw, 0xC3, bytes + 2 * GUARD_BYTES);
    memset(scr_raw, 0xD4, bytes + 2 * GUARD_BYTES);

    uint8_t *in  = in_raw + GUARD_BYTES;
    uint8_t *out = out_raw + GUARD_BYTES;
    uint8_t *dec = dec_raw + GUARD_BYTES;
    uint8_t *scr = scr_raw + GUARD_BYTES;

    fill_pattern(in, bytes, pat, 0x123456789abcdef0ULL ^ (size * 17u + es * 31u + (size_t)pat));

    int rc = neoshuf_encode_block_tier(tier, (char *)out, (const char *)in, (char *)scr, size, es);
    if (rc != 0) {
        fprintf(stderr, "FAIL: encode rc=%d tier=%s size=%zu es=%zu\n",
                rc, neoshuf_tier_name(tier), size, es);
        return 1;
    }
    if (check_guard(out_raw, bytes, 0xB2, "encode out")) return 1;

    if (neoshuf_encode_block_tier(scalar_tier, (char *)ref_out, (const char *)in,
                                  (char *)scr, size, es) != 0)
        return 1;
    if (bytes > 0 && memcmp(out, ref_out, bytes) != 0) {
        fprintf(stderr, "FAIL: encode mismatch vs scalar tier=%s size=%zu es=%zu pat=%d\n",
                neoshuf_tier_name(tier), size, es, pat);
        return 1;
    }

#ifdef HAVE_KCB_REF
    if (bitshuf_encode_block((char *)ref_out, (const char *)in, (char *)scr, size, es) != 0)
        return 1;
    if (bytes > 0 && memcmp(out, ref_out, bytes) != 0) {
        fprintf(stderr, "FAIL: encode mismatch vs kcb tier=%s size=%zu es=%zu pat=%d\n",
                neoshuf_tier_name(tier), size, es, pat);
        return 1;
    }
#endif

    rc = neoshuf_decode_block_tier(tier, (char *)dec, (const char *)out, (char *)scr, size, es);
    if (rc != 0) {
        fprintf(stderr, "FAIL: decode rc=%d tier=%s size=%zu es=%zu\n",
                rc, neoshuf_tier_name(tier), size, es);
        return 1;
    }
    if (check_guard(dec_raw, bytes, 0xC3, "decode out")) return 1;
    if (bytes > 0 && memcmp(dec, in, bytes) != 0) {
        fprintf(stderr, "FAIL: roundtrip mismatch tier=%s size=%zu es=%zu pat=%d\n",
                neoshuf_tier_name(tier), size, es, pat);
        return 1;
    }

    (*checks)++;
    free(in_raw); free(out_raw); free(dec_raw); free(ref_out); free(scr_raw);
    return 0;
}

int main(int argc, char **argv) {
    int quick = (argc > 1 && strcmp(argv[1], "quick") == 0);
    int scalar_tier = find_scalar_tier();
    if (scalar_tier < 0) {
        fprintf(stderr, "FAIL: scalar tier not found\n");
        return 1;
    }

    /* API error checks */
    char buf[64], out[64], scr[64];
    memset(buf, 0, sizeof(buf));
    memset(out, 0x5A, sizeof(out));
    memset(scr, 0x7E, sizeof(scr));
    if (neoshuf_encode_block(out, buf, scr, 7, 1) != -1 ||
        neoshuf_decode_block(out, buf, scr, 15, 2) != -1 ||
        neoshuf_encode_block(out, buf, NULL, 16, 2) != -1 ||
        neoshuf_decode_block(out, buf, NULL, 16, 4) != -1 ||
        neoshuf_encode_block(out, buf, NULL, 16, 1) != 0 ||
        neoshuf_decode_block(out, buf, NULL, 16, 1) != 0) {
        fprintf(stderr, "FAIL: API error handling check failed\n");
        return 1;
    }
    if (out[0] != 0 || scr[0] != 0x7E) {
        fprintf(stderr, "FAIL: unexpected scratch modification\n");
        return 1;
    }

    static const size_t elem_sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
    static const size_t sizes_full[] = {
        0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 120, 128, 136, 248, 256,
        512, 520, 1024, 1032, 2048, 4096, 4616, 8192, 16384, 32768, 65536, 126976, 131072
    };
    static const size_t sizes_quick[] = {
        0, 8, 16, 24, 32, 64, 120, 128, 136, 256, 512, 520, 1024, 2048, 4616, 8192
    };
    const size_t *sizes = quick ? sizes_quick : sizes_full;
    const size_t n_sizes = quick ? (sizeof(sizes_quick) / sizeof(sizes_quick[0]))
                                 : (sizeof(sizes_full) / sizeof(sizes_full[0]));

    size_t checks = 0;
    int tiers = neoshuf_tier_count();
    printf("neoshuf active backend: %s (tiers=%d)\n", neoshuf_backend_name(), tiers);

    for (int t = 0; t < tiers; t++) {
        if (!neoshuf_tier_supported(t)) {
            printf("  tier %-16s : unsupported on this CPU (skipped)\n", neoshuf_tier_name(t));
            continue;
        }
        size_t tier_checks = 0;
        for (size_t ei = 0; ei < sizeof(elem_sizes) / sizeof(elem_sizes[0]); ei++) {
            size_t es = elem_sizes[ei];
            for (size_t si = 0; si < n_sizes; si++) {
                size_t sz = sizes[si];
                if (sz * es > (quick ? 131072u : 2097152u))
                    continue;
                int max_pat = (sz <= 8192) ? 3 : 1;
                for (int pat = 0; pat <= max_pat; pat++) {
                    if (run_tier_case(t, scalar_tier, sz, es, pat, &tier_checks) != 0)
                        return 1;
                }
            }
        }
        checks += tier_checks;
        printf("  tier %-16s : PASS (%zu cases)\n", neoshuf_tier_name(t), tier_checks);
    }

    /* Also test public API roundtrip directly */
    uint8_t *a = (uint8_t *)malloc(253952);
    uint8_t *b = (uint8_t *)malloc(253952);
    uint8_t *c = (uint8_t *)malloc(253952);
    uint8_t *s = (uint8_t *)malloc(253952);
    fill_pattern(a, 253952, 0, 42);
    if (neoshuf_encode_block((char *)b, (const char *)a, (char *)s, 253952 / 2, 2) != 0 ||
        neoshuf_decode_block((char *)c, (const char *)b, (char *)s, 253952 / 2, 2) != 0 ||
        memcmp(a, c, 253952) != 0) {
        fprintf(stderr, "FAIL: public API 248k uint16 roundtrip\n");
        return 1;
    }
    checks++;
    free(a); free(b); free(c); free(s);

    printf("ALL PASS (%zu total checks)\n", checks);
    return 0;
}
