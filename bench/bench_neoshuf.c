/*
 * Throughput benchmark: neoshuf (all supported tiers) vs kcb reference.
 * Encode and decode GB/s across block sizes (bytes) and dtypes.
 * Rows "<tier>+zz" time the centre + zigzag calls (neoshuf_*_block_zz).
 *
 *   bench_neoshuf [REPS [BYTES [OFFSET]]]     defaults: 5 reps, 64 MiB, offset 0
 *
 * OFFSET: every buffer (input, output, scratch) starts OFFSET bytes past a
 * 64-byte boundary.  glibc malloc returns large blocks 16 bytes past one, so
 * OFFSET = 16 shows what callers with malloc'd buffers get; 0 is the best case.
 *
 * SPDX-License-Identifier: MIT
 */
#define _POSIX_C_SOURCE 200809L

#include "neoshuf.h"
#include "../src/neoshuf_internal.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef HAVE_KCB_REF
int bitshuf_encode_block(char *restrict out, const char *restrict in,
                         char *restrict scratch, size_t size, size_t elem_size);
int bitshuf_decode_block(char *restrict out, const char *restrict in,
                         char *restrict scratch, size_t size, size_t elem_size);
#endif

static double now_sec(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

static void fill_data(uint8_t *buf, size_t bytes) {
    uint64_t rng = 0x9e3779b97f4a7c15ULL;
    for (size_t i = 0; i < bytes; i += 8) {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        memcpy(buf + i, &rng, 8);
    }
}

typedef int (*bench_fn)(int ctx, char *out, const char *in, char *scr, size_t sz, size_t es);

static int call_tier_enc(int tier, char *out, const char *in, char *scr, size_t sz, size_t es) {
    return neoshuf_encode_block_tier(tier, out, in, scr, sz, es);
}
static int call_tier_dec(int tier, char *out, const char *in, char *scr, size_t sz, size_t es) {
    return neoshuf_decode_block_tier(tier, out, in, scr, sz, es);
}
#define BENCH_ZZ_CENTER 0x8000800080008000ULL
static int call_tier_enc_zz(int tier, char *out, const char *in, char *scr, size_t sz, size_t es) {
    return neoshuf_encode_block_zz_tier(tier, out, in, scr, sz, es, BENCH_ZZ_CENTER);
}
static int call_tier_dec_zz(int tier, char *out, const char *in, char *scr, size_t sz, size_t es) {
    return neoshuf_decode_block_zz_tier(tier, out, in, scr, sz, es, BENCH_ZZ_CENTER);
}
#ifdef HAVE_KCB_REF
static int call_kcb_enc(int ctx, char *out, const char *in, char *scr, size_t sz, size_t es) {
    (void)ctx;
    return bitshuf_encode_block(out, in, scr, sz, es);
}
static int call_kcb_dec(int ctx, char *out, const char *in, char *scr, size_t sz, size_t es) {
    (void)ctx;
    return bitshuf_decode_block(out, in, scr, sz, es);
}
#endif

static double bench_stream(bench_fn fn, int ctx, uint8_t *dst, const uint8_t *src,
                           uint8_t *scr, size_t total, size_t blk_bytes, size_t es, int reps) {
    const size_t blk_elems = blk_bytes / es;
    /* warmup */
    for (size_t off = 0; off + blk_bytes <= total; off += blk_bytes)
        fn(ctx, (char *)(dst + off), (const char *)(src + off), (char *)scr, blk_elems, es);

    double best = 1e9;
    size_t done = (total / blk_bytes) * blk_bytes;
    for (int r = 0; r < reps; r++) {
        double t0 = now_sec();
        for (size_t off = 0; off + blk_bytes <= total; off += blk_bytes)
            fn(ctx, (char *)(dst + off), (const char *)(src + off), (char *)scr, blk_elems, es);
        double dt = now_sec() - t0;
        if (dt < best) best = dt;
    }
    return (double)done / best / 1e9;
}

static const size_t blk_sizes[] = {
    8192u, 57344u, 65536u, 131072u, 253952u, 262144u, 524288u
};
#define N_BLK (sizeof(blk_sizes) / sizeof(blk_sizes[0]))

static void bench_row(const char *label, bench_fn enc_fn, bench_fn dec_fn, int ctx,
                      uint8_t *enc, uint8_t *dec, const uint8_t *in, uint8_t *scr,
                      size_t total, size_t es, int reps) {
    printf("%-18s", label);
    for (size_t bi = 0; bi < N_BLK; bi++) {
        size_t blk = blk_sizes[bi];
        double e_gb = bench_stream(enc_fn, ctx, enc, in, scr, total, blk, es, reps);
        double d_gb = bench_stream(dec_fn, ctx, dec, enc, scr, total, blk, es, reps);
        printf(" | %5.2f / %5.2f", e_gb, d_gb);
        fflush(stdout);
    }
    printf("\n");
}

static uint8_t *alloc64(size_t n) {
    void *p = NULL;
    if (posix_memalign(&p, 64, n + 64) != 0) abort();
    return (uint8_t *)p;
}

int main(int argc, char **argv) {
    const size_t total = (argc > 2) ? (size_t)strtoull(argv[2], NULL, 10) : (64u * 1024u * 1024u);
    const int reps = (argc > 1) ? atoi(argv[1]) : 5;
    const size_t offset = (argc > 3) ? (size_t)strtoull(argv[3], NULL, 10) % 64u : 0;
    static const size_t elem_sizes[] = {1, 2, 4, 8};

    uint8_t *in_mem  = alloc64(total);
    uint8_t *enc_mem = alloc64(total);
    uint8_t *dec_mem = alloc64(total);
    uint8_t *scr_mem = alloc64(524288u);
    uint8_t *in  = in_mem + offset;
    uint8_t *enc = enc_mem + offset;
    uint8_t *dec = dec_mem + offset;
    uint8_t *scr = scr_mem + offset;
    fill_data(in, total);
    memset(enc, 0, total);
    memset(dec, 0, total);
    memset(scr, 0, 524288u);

    /* Measure memcpy baseline */
    memcpy(enc, in, total);
    double mem_best = 1e9;
    for (int r = 0; r < reps; r++) {
        double t0 = now_sec();
        memcpy(enc, in, total);
        double dt = now_sec() - t0;
        if (dt < mem_best) mem_best = dt;
    }
    printf("Backend: %s | %.1f MiB memcpy: %.2f GB/s | reps=%d | buffers 64-byte boundary + %zu\n\n",
           neoshuf_backend_name(), (double)total / (1024.0 * 1024.0),
           (double)total / mem_best / 1e9, reps, offset);

    int tiers = neoshuf_tier_count();
    for (size_t ei = 0; ei < sizeof(elem_sizes) / sizeof(elem_sizes[0]); ei++) {
        size_t es = elem_sizes[ei];
        printf("=== elem_size = %zu (GB/s enc / dec) ===\n", es);
        printf("%-18s", "impl");
        for (size_t bi = 0; bi < N_BLK; bi++)
            printf(" | %7zuK    ", blk_sizes[bi] / 1024u);
        printf("\n");

        for (int t = 0; t < tiers; t++) {
            if (!neoshuf_tier_supported(t)) continue;
            if (strcmp(neoshuf_tier_name(t), "scalar") == 0 && tiers > 1) continue;
            char label[32];
            snprintf(label, sizeof(label), "%s+zz", neoshuf_tier_name(t));
            bench_row(neoshuf_tier_name(t), call_tier_enc, call_tier_dec, t,
                      enc, dec, in, scr, total, es, reps);
            bench_row(label, call_tier_enc_zz, call_tier_dec_zz, t,
                      enc, dec, in, scr, total, es, reps);
        }
#ifdef HAVE_KCB_REF
        bench_row("kcb", call_kcb_enc, call_kcb_dec, 0, enc, dec, in, scr, total, es, reps);
#endif
        printf("\n");
    }

    free(in_mem); free(enc_mem); free(dec_mem); free(scr_mem);
    return 0;
}
