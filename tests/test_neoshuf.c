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

/*
 * Independent reference for centre + zigzag: each native-endian element of
 * `es` bytes, in its own unsigned width:  d = x - c;  x = (d << 1) ^ -(d >> (N-1)).
 */
static void zz_ref(uint8_t *buf, size_t size, size_t es, uint64_t c) {
    for (size_t i = 0; i < size; i++) {
        uint8_t *p = buf + i * es;
        if (es == 1) {
            uint8_t d = (uint8_t)(p[0] - (uint8_t)c);
            p[0] = (uint8_t)((d << 1) ^ (0u - (d >> 7)));
        } else if (es == 2) {
            uint16_t x;
            memcpy(&x, p, 2);
            uint16_t d = (uint16_t)(x - (uint16_t)c);
            x = (uint16_t)((d << 1) ^ (0u - (d >> 15)));
            memcpy(p, &x, 2);
        } else if (es == 4) {
            uint32_t x;
            memcpy(&x, p, 4);
            uint32_t d = x - (uint32_t)c;
            x = (d << 1) ^ (0u - (d >> 31));
            memcpy(p, &x, 4);
        } else {
            uint64_t x;
            memcpy(&x, p, 8);
            uint64_t d = x - c;
            x = (d << 1) ^ (0 - (d >> 63));
            memcpy(p, &x, 8);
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

/* Buffer placement: with g_place set, in/out/dec and scratch start at these
   offsets modulo 64 (the line-alignment peel in the encode kernels); otherwise
   wherever malloc puts them. */
static int g_place = 0;
static size_t g_in_mod, g_out_mod, g_scr_mod;
#define PLACE_SLACK 64

static uint8_t *place(uint8_t *raw, size_t mod) {
    if (!g_place)
        return raw;
    return raw + ((mod - ((size_t)(uintptr_t)(raw + GUARD_BYTES) & 63u)) & 63u);
}

static int find_scalar_tier(void) {
    int n = neoshuf_tier_count();
    for (int t = 0; t < n; t++) {
        if (strcmp(neoshuf_tier_name(t), "scalar") == 0)
            return t;
    }
    return -1;
}

/*
 * zz = 0: plain encode/decode.  zz = 1: the centre + zigzag calls, checked
 * against the plain scalar encode of zz_ref(input) and for round trip.
 */
static int run_tier_case(int tier, int scalar_tier, size_t size, size_t es, int pat,
                         int zz, uint64_t center, size_t *checks) {
    const size_t bytes = size * es;
    uint8_t *in_mem   = (uint8_t *)malloc(bytes + 2 * GUARD_BYTES + PLACE_SLACK);
    uint8_t *out_mem  = (uint8_t *)malloc(bytes + 2 * GUARD_BYTES + PLACE_SLACK);
    uint8_t *dec_mem  = (uint8_t *)malloc(bytes + 2 * GUARD_BYTES + PLACE_SLACK);
    uint8_t *ref_in   = (uint8_t *)malloc(bytes + 1);
    uint8_t *ref_out  = (uint8_t *)malloc(bytes + 1);
    uint8_t *scr_mem  = (uint8_t *)malloc(bytes + 2 * GUARD_BYTES + PLACE_SLACK);
    if (!in_mem || !out_mem || !dec_mem || !ref_in || !ref_out || !scr_mem) {
        fprintf(stderr, "OOM\n");
        return 1;
    }
    uint8_t *in_raw  = place(in_mem, g_in_mod);
    uint8_t *out_raw = place(out_mem, g_out_mod);
    uint8_t *dec_raw = place(dec_mem, g_out_mod);
    uint8_t *scr_raw = place(scr_mem, g_scr_mod);
    memset(in_raw,  0xA1, bytes + 2 * GUARD_BYTES);
    memset(out_raw, 0xB2, bytes + 2 * GUARD_BYTES);
    memset(dec_raw, 0xC3, bytes + 2 * GUARD_BYTES);
    memset(scr_raw, 0xD4, bytes + 2 * GUARD_BYTES);

    uint8_t *in  = in_raw + GUARD_BYTES;
    uint8_t *out = out_raw + GUARD_BYTES;
    uint8_t *dec = dec_raw + GUARD_BYTES;
    uint8_t *scr = scr_raw + GUARD_BYTES;

    fill_pattern(in, bytes, pat, 0x123456789abcdef0ULL ^ (size * 17u + es * 31u + (size_t)pat));
    if (bytes > 0)
        memcpy(ref_in, in, bytes);

    int rc = zz ? neoshuf_encode_block_zz_tier(tier, (char *)out, (const char *)in, (char *)scr,
                                               size, es, center)
                : neoshuf_encode_block_tier(tier, (char *)out, (const char *)in, (char *)scr, size, es);
    if (rc != 0) {
        fprintf(stderr, "FAIL: encode rc=%d tier=%s size=%zu es=%zu zz=%d\n",
                rc, neoshuf_tier_name(tier), size, es, zz);
        return 1;
    }
    if (check_guard(out_raw, bytes, 0xB2, "encode out")) return 1;
    if (bytes > 0 && memcmp(in, ref_in, bytes) != 0) {
        fprintf(stderr, "FAIL: encode modified its input tier=%s size=%zu es=%zu zz=%d\n",
                neoshuf_tier_name(tier), size, es, zz);
        return 1;
    }
    if (zz)
        zz_ref(ref_in, size, es, center);

    if (neoshuf_encode_block_tier(scalar_tier, (char *)ref_out, (const char *)ref_in,
                                  (char *)scr, size, es) != 0)
        return 1;
    if (bytes > 0 && memcmp(out, ref_out, bytes) != 0) {
        fprintf(stderr, "FAIL: encode mismatch vs scalar tier=%s size=%zu es=%zu pat=%d zz=%d c=%llx\n",
                neoshuf_tier_name(tier), size, es, pat, zz, (unsigned long long)center);
        return 1;
    }

#ifdef HAVE_KCB_REF
    if (bitshuf_encode_block((char *)ref_out, (const char *)ref_in, (char *)scr, size, es) != 0)
        return 1;
    if (bytes > 0 && memcmp(out, ref_out, bytes) != 0) {
        fprintf(stderr, "FAIL: encode mismatch vs kcb tier=%s size=%zu es=%zu pat=%d zz=%d\n",
                neoshuf_tier_name(tier), size, es, pat, zz);
        return 1;
    }
#endif

    rc = zz ? neoshuf_decode_block_zz_tier(tier, (char *)dec, (const char *)out, (char *)scr,
                                           size, es, center)
            : neoshuf_decode_block_tier(tier, (char *)dec, (const char *)out, (char *)scr, size, es);
    if (rc != 0) {
        fprintf(stderr, "FAIL: decode rc=%d tier=%s size=%zu es=%zu zz=%d\n",
                rc, neoshuf_tier_name(tier), size, es, zz);
        return 1;
    }
    if (check_guard(dec_raw, bytes, 0xC3, "decode out")) return 1;
    if (bytes > 0 && memcmp(dec, in, bytes) != 0) {
        fprintf(stderr, "FAIL: roundtrip mismatch tier=%s size=%zu es=%zu pat=%d zz=%d c=%llx\n",
                neoshuf_tier_name(tier), size, es, pat, zz, (unsigned long long)center);
        return 1;
    }

    (*checks)++;
    free(in_mem); free(out_mem); free(dec_mem); free(ref_in); free(ref_out); free(scr_mem);
    return 0;
}

int main(int argc, char **argv) {
    int quick = (argc > 1 && strcmp(argv[1], "quick") == 0);
    int scalar_tier = find_scalar_tier();
    if (scalar_tier < 0) {
        fprintf(stderr, "FAIL: scalar tier not found\n");
        return 1;
    }

    char ver[64];
    snprintf(ver, sizeof(ver), "%d.%d.%d", NEOSHUF_VERSION_NUMBER / 10000,
             NEOSHUF_VERSION_NUMBER / 100 % 100, NEOSHUF_VERSION_NUMBER % 100);
    if (strcmp(neoshuf_version(), NEOSHUF_VERSION) != 0 || strcmp(ver, NEOSHUF_VERSION) != 0) {
        fprintf(stderr, "FAIL: version: library %s, header %s, number %s\n",
                neoshuf_version(), NEOSHUF_VERSION, ver);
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
    /* centre + zigzag: same size/scratch rules, and elem_size must be 1, 2, 4 or 8 */
    if (neoshuf_encode_block_zz(out, buf, scr, 7, 1, 0) != -1 ||
        neoshuf_decode_block_zz(out, buf, scr, 15, 2, 0) != -1 ||
        neoshuf_encode_block_zz(out, buf, NULL, 16, 2, 0) != -1 ||
        neoshuf_decode_block_zz(out, buf, NULL, 16, 8, 0) != -1 ||
        neoshuf_encode_block_zz(out, buf, scr, 16, 0, 0) != -1 ||
        neoshuf_encode_block_zz(out, buf, scr, 8, 3, 0) != -1 ||
        neoshuf_decode_block_zz(out, buf, scr, 8, 3, 0) != -1 ||
        neoshuf_encode_block_zz(out, buf, scr, 8, 16, 0) != -1 ||
        neoshuf_decode_block_zz(out, buf, scr, 8, 16, 0) != -1 ||
        neoshuf_encode_block_zz(out, buf, NULL, 16, 1, 0) != 0 ||
        neoshuf_decode_block_zz(out, buf, NULL, 16, 1, 0) != 0) {
        fprintf(stderr, "FAIL: zz API error handling check failed\n");
        return 1;
    }

    static const size_t elem_sizes[] = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
    /* centres for the zz cases: 0, all-ones, and around the sign bit of every width */
    static const uint64_t centers[] = {
        0, 1, ~0ULL, 0x7f7f7f7f7f7f7f7fULL, 0x8080808080808080ULL,
        0x8000000000000001ULL, 0x0123456789abcdefULL
    };
    static const size_t sizes_full[] = {
        0, 8, 16, 24, 32, 40, 48, 56, 64, 72, 120, 128, 136, 248, 256,
        512, 520, 1024, 1032, 1536, 2048, 2560, 2568, 4096, 4616, 8192, 16384, 32768,
        32832, 65024, 65536, 126976, 131072
    };
    static const size_t sizes_quick[] = {
        0, 8, 16, 24, 32, 64, 120, 128, 136, 256, 512, 520, 1024, 2048, 4616, 8192
    };
    const size_t *sizes = quick ? sizes_quick : sizes_full;
    const size_t n_sizes = quick ? (sizeof(sizes_quick) / sizeof(sizes_quick[0]))
                                 : (sizeof(sizes_full) / sizeof(sizes_full[0]));

    size_t checks = 0;
    int tiers = neoshuf_tier_count();
    printf("neoshuf %s active backend: %s (tiers=%d)\n", neoshuf_version(),
           neoshuf_backend_name(), tiers);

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
                    if (run_tier_case(t, scalar_tier, sz, es, pat, 0, 0, &tier_checks) != 0)
                        return 1;
                    if (es != 1 && es != 2 && es != 4 && es != 8)
                        continue;
                    size_t n_c = (sz <= 8192) ? sizeof(centers) / sizeof(centers[0]) : 2;
                    for (size_t ci = 0; ci < n_c; ci++) {
                        if (run_tier_case(t, scalar_tier, sz, es, pat, 1,
                                          centers[(ci + (size_t)pat) % (sizeof(centers) / sizeof(centers[0]))],
                                          &tier_checks) != 0)
                            return 1;
                    }
                }
            }
        }
        checks += tier_checks;
        printf("  tier %-16s : PASS (%zu cases)\n", neoshuf_tier_name(t), tier_checks);
    }

    /* Buffers at assorted offsets modulo 64 (8-byte multiples take the encode
       kernels' line-alignment peel; odd ones must skip it), around 4 KiB
       plane strides. */
    {
        static const size_t out_mods[] = {0, 8, 16, 48, 56, 1, 3, 40};
        static const size_t in_mods[]  = {0, 16, 1, 16, 0, 16, 5, 0};
        static const size_t scr_mods[] = {16, 0, 16, 40, 5, 16, 0, 1};
        static const size_t place_sizes[] = {2560, 4096, 32768, 32832, 65536};
        static const size_t place_es[] = {1, 2, 4, 8};
        size_t place_checks = 0;
        g_place = 1;
        for (int t = 0; t < tiers; t++) {
            if (!neoshuf_tier_supported(t))
                continue;
            for (size_t ei = 0; ei < sizeof(place_es) / sizeof(place_es[0]); ei++)
                for (size_t si = 0; si < sizeof(place_sizes) / sizeof(place_sizes[0]); si++)
                    for (size_t k = 0; k < sizeof(out_mods) / sizeof(out_mods[0]); k++) {
                        g_out_mod = out_mods[k];
                        g_in_mod = in_mods[k];
                        g_scr_mod = scr_mods[k];
                        if (run_tier_case(t, scalar_tier, place_sizes[si], place_es[ei], (int)(k & 3),
                                          0, 0, &place_checks) != 0 ||
                            run_tier_case(t, scalar_tier, place_sizes[si], place_es[ei], (int)(k & 3),
                                          1, 1000, &place_checks) != 0) {
                            fprintf(stderr, "  (buffers at in %% 64 = %zu, out %% 64 = %zu, scratch %% 64 = %zu)\n",
                                    g_in_mod, g_out_mod, g_scr_mod);
                            return 1;
                        }
                    }
        }
        g_place = 0;
        checks += place_checks;
        printf("  buffer placement      : PASS (%zu cases)\n", place_checks);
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

    /* Public zz API: matches plain encode of the reference transform, round trips,
       and center = 0 is not the plain encode (the zigzag is always applied). */
    const uint64_t c0 = 1000;
    if (neoshuf_encode_block_zz((char *)b, (const char *)a, (char *)s, 253952 / 2, 2, c0) != 0 ||
        neoshuf_decode_block_zz((char *)c, (const char *)b, (char *)s, 253952 / 2, 2, c0) != 0 ||
        memcmp(a, c, 253952) != 0) {
        fprintf(stderr, "FAIL: public API 248k uint16 zz roundtrip\n");
        return 1;
    }
    memcpy(c, a, 253952);
    zz_ref(c, 253952 / 2, 2, c0);
    if (neoshuf_encode_block((char *)a, (const char *)c, (char *)s, 253952 / 2, 2) != 0 ||
        memcmp(a, b, 253952) != 0) {
        fprintf(stderr, "FAIL: public API zz encode != encode(zz_ref)\n");
        return 1;
    }
    fill_pattern(a, 253952, 0, 42);
    if (neoshuf_encode_block_zz((char *)b, (const char *)a, (char *)s, 253952 / 2, 2, 0) != 0 ||
        neoshuf_encode_block((char *)c, (const char *)a, (char *)s, 253952 / 2, 2) != 0 ||
        memcmp(b, c, 253952) == 0) {
        fprintf(stderr, "FAIL: zz with center 0 should differ from plain encode\n");
        return 1;
    }
    checks += 3;
    free(a); free(b); free(c); free(s);

    printf("ALL PASS (%zu total checks)\n", checks);
    return 0;
}
