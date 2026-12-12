/*
 * Host-executable ELFv2 little-endian emulation test for src/neoshuf_vsx.h.
 *
 * Emulates the exact POWER8/POWER9 <altivec.h> vector primitives used by
 * neoshuf_vsx.h and compares all VSX bit/byte kernels (direct and 4K-tiled)
 * against scalar / kcb reference across sizes and element widths.
 *
 * SPDX-License-Identifier: MIT
 */
#define NEOSHUF_VSX_EMU 1

#include "../src/neoshuf_internal.h"
#include "../src/neoshuf_scalar.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint8_t  nshuf_v16u8 __attribute__((vector_size(16)));
typedef int8_t   nshuf_v16i8 __attribute__((vector_size(16)));
typedef uint16_t nshuf_v8u16 __attribute__((vector_size(16)));
typedef int16_t  nshuf_v8i16 __attribute__((vector_size(16)));
typedef uint32_t nshuf_v4u32 __attribute__((vector_size(16)));
typedef int32_t  nshuf_v4i32 __attribute__((vector_size(16)));
typedef uint64_t nshuf_v2u64 __attribute__((vector_size(16)));
typedef int64_t  nshuf_v2i64 __attribute__((vector_size(16)));

static inline nshuf_v16u8 vec_xl(int off, const unsigned char *p) {
    nshuf_v16u8 v = {0};
    memcpy(&v, p + off, 16);
    return v;
}

static inline void vec_xst(nshuf_v16u8 v, int off, unsigned char *p) {
    memcpy(p + off, &v, 16);
}

static inline nshuf_v16u8 emu_splats_u8(unsigned char x) {
    uint8_t t[16];
    nshuf_v16u8 v;
    for (int i = 0; i < 16; i++) t[i] = x;
    memcpy(&v, t, 16);
    return v;
}

static inline nshuf_v8u16 emu_splats_u16(unsigned short x) {
    uint16_t t[8];
    nshuf_v8u16 v;
    for (int i = 0; i < 8; i++) t[i] = x;
    memcpy(&v, t, 16);
    return v;
}

static inline nshuf_v4u32 emu_splats_u32(unsigned int x) {
    nshuf_v4u32 v = {x, x, x, x};
    return v;
}

static inline nshuf_v2u64 emu_splats_u64(unsigned long long x) {
    nshuf_v2u64 v = {x, x};
    return v;
}

#define vec_splats(x) _Generic((x), \
    unsigned char:  emu_splats_u8,  \
    unsigned short: emu_splats_u16, \
    unsigned int:   emu_splats_u32, \
    unsigned long long: emu_splats_u64)(x)

static inline nshuf_v16u8 vec_sl_u8(nshuf_v16u8 a, nshuf_v16u8 s) {
    uint8_t t[16];
    nshuf_v16u8 r;
    for (int i = 0; i < 16; i++) t[i] = (uint8_t)(a[i] << (s[i] & 7u));
    memcpy(&r, t, 16);
    return r;
}

static inline nshuf_v8u16 vec_sl_u16(nshuf_v8u16 a, nshuf_v8u16 s) {
    uint16_t t[8];
    nshuf_v8u16 r;
    for (int i = 0; i < 8; i++) t[i] = (uint16_t)(a[i] << (s[i] & 15u));
    memcpy(&r, t, 16);
    return r;
}

#define vec_sl(a, s) _Generic((a), \
    nshuf_v16u8: vec_sl_u8,        \
    nshuf_v8u16: vec_sl_u16)(a, s)

static inline nshuf_v16u8 vec_sr_u8(nshuf_v16u8 a, nshuf_v16u8 s) {
    uint8_t t[16];
    nshuf_v16u8 r;
    for (int i = 0; i < 16; i++) t[i] = (uint8_t)(a[i] >> (s[i] & 7u));
    memcpy(&r, t, 16);
    return r;
}

static inline nshuf_v8u16 vec_sr_u16(nshuf_v8u16 a, nshuf_v8u16 s) {
    uint16_t t[8];
    nshuf_v8u16 r;
    for (int i = 0; i < 8; i++) t[i] = (uint16_t)(a[i] >> (s[i] & 15u));
    memcpy(&r, t, 16);
    return r;
}

#define vec_sr(a, s) _Generic((a), \
    nshuf_v16u8: vec_sr_u8,        \
    nshuf_v8u16: vec_sr_u16)(a, s)

static inline nshuf_v16u8 vec_sel_u8(nshuf_v16u8 a, nshuf_v16u8 b, nshuf_v16u8 m) {
    return (nshuf_v16u8)((a & (nshuf_v16u8)(~m)) | (b & m));
}

static inline nshuf_v8u16 vec_sel_u16(nshuf_v8u16 a, nshuf_v8u16 b, nshuf_v8u16 m) {
    return (nshuf_v8u16)((a & (nshuf_v8u16)(~m)) | (b & m));
}

#define vec_sel(a, b, m) _Generic((a), \
    nshuf_v16u8: vec_sel_u8,           \
    nshuf_v8u16: vec_sel_u16)(a, b, m)

static inline nshuf_v16u8 vec_pack(nshuf_v8u16 a, nshuf_v8u16 b) {
    uint8_t t[16];
    nshuf_v16u8 r;
    for (int i = 0; i < 8; i++) {
        t[i]     = (uint8_t)(a[i] & 0xffu);
        t[i + 8] = (uint8_t)(b[i] & 0xffu);
    }
    memcpy(&r, t, 16);
    return r;
}

/* On little-endian POWER (vupklsb / vupkhsb): unpackh -> elements 0..7, unpackl -> 8..15 */
static inline nshuf_v8u16 vec_unpackh(nshuf_v16i8 a) {
    uint16_t t[8];
    nshuf_v8u16 r;
    for (int i = 0; i < 8; i++) t[i] = (uint16_t)(int16_t)a[i];
    memcpy(&r, t, 16);
    return r;
}

static inline nshuf_v8u16 vec_unpackl(nshuf_v16i8 a) {
    uint16_t t[8];
    nshuf_v8u16 r;
    for (int i = 0; i < 8; i++) t[i] = (uint16_t)(int16_t)a[i + 8];
    memcpy(&r, t, 16);
    return r;
}

static inline nshuf_v16u8 vec_mergeh_u8(nshuf_v16u8 a, nshuf_v16u8 b) {
    uint8_t t[16];
    nshuf_v16u8 r;
    for (int i = 0; i < 8; i++) { t[2 * i] = a[i]; t[2 * i + 1] = b[i]; }
    memcpy(&r, t, 16);
    return r;
}
static inline nshuf_v8u16 vec_mergeh_u16(nshuf_v8u16 a, nshuf_v8u16 b) {
    uint16_t t[8];
    nshuf_v8u16 r;
    for (int i = 0; i < 4; i++) { t[2 * i] = a[i]; t[2 * i + 1] = b[i]; }
    memcpy(&r, t, 16);
    return r;
}
static inline nshuf_v4u32 vec_mergeh_u32(nshuf_v4u32 a, nshuf_v4u32 b) {
    uint32_t t[4];
    nshuf_v4u32 r;
    for (int i = 0; i < 2; i++) { t[2 * i] = a[i]; t[2 * i + 1] = b[i]; }
    memcpy(&r, t, 16);
    return r;
}
#define vec_mergeh(a, b) _Generic((a), \
    nshuf_v16u8: vec_mergeh_u8,        \
    nshuf_v8u16: vec_mergeh_u16,       \
    nshuf_v4u32: vec_mergeh_u32)(a, b)

static inline nshuf_v16u8 vec_mergel_u8(nshuf_v16u8 a, nshuf_v16u8 b) {
    uint8_t t[16];
    nshuf_v16u8 r;
    for (int i = 0; i < 8; i++) { t[2 * i] = a[i + 8]; t[2 * i + 1] = b[i + 8]; }
    memcpy(&r, t, 16);
    return r;
}
static inline nshuf_v8u16 vec_mergel_u16(nshuf_v8u16 a, nshuf_v8u16 b) {
    uint16_t t[8];
    nshuf_v8u16 r;
    for (int i = 0; i < 4; i++) { t[2 * i] = a[i + 4]; t[2 * i + 1] = b[i + 4]; }
    memcpy(&r, t, 16);
    return r;
}
static inline nshuf_v4u32 vec_mergel_u32(nshuf_v4u32 a, nshuf_v4u32 b) {
    uint32_t t[4];
    nshuf_v4u32 r;
    for (int i = 0; i < 2; i++) { t[2 * i] = a[i + 2]; t[2 * i + 1] = b[i + 2]; }
    memcpy(&r, t, 16);
    return r;
}
#define vec_mergel(a, b) _Generic((a), \
    nshuf_v16u8: vec_mergel_u8,        \
    nshuf_v8u16: vec_mergel_u16,       \
    nshuf_v4u32: vec_mergel_u32)(a, b)

#include "../src/neoshuf_vsx.h"

/* zz = 0: plain kernels; zz = 1: centre + zigzag twins with `center`. */
static void run_strip_encode(const struct neoshuf_ops *ops, uint8_t *out,
                             const uint8_t *in, size_t size, size_t es,
                             int zz, uint64_t center) {
    const size_t p_full = size / 8;
    if (es == 1) {
        if (zz) ops->trans_bit_zz(out, in, size, p_full, center);
        else    ops->trans_bit(out, in, size, p_full);
        return;
    }
    uint8_t *scr = (uint8_t *)malloc(size * es);
    if (zz) {
        if (es == 2)      ops->trans_byte_2_zz(scr, in, size, size, center);
        else if (es == 4) ops->trans_byte_4_zz(scr, in, size, size, center);
        else if (es == 8) ops->trans_byte_8_zz(scr, in, size, size, center);
    } else {
        if (es == 2)      ops->trans_byte_2(scr, in, size, size);
        else if (es == 4) ops->trans_byte_4(scr, in, size, size);
        else if (es == 8) ops->trans_byte_8(scr, in, size, size);
    }
    for (size_t b = 0; b < es; b++)
        ops->trans_bit(out + b * size, scr + b * size, size, p_full);
    free(scr);
}

static void run_strip_decode(const struct neoshuf_ops *ops, uint8_t *out,
                             const uint8_t *in, size_t size, size_t es,
                             int zz, uint64_t center) {
    const size_t p_full = size / 8;
    if (es == 1) {
        if (zz) ops->untrans_bit_zz(out, in, size, p_full, center);
        else    ops->untrans_bit(out, in, size, p_full);
        return;
    }
    uint8_t *scr = (uint8_t *)malloc(size * es);
    for (size_t b = 0; b < es; b++)
        ops->untrans_bit(scr + b * size, in + b * size, size, p_full);
    if (zz) {
        if (es == 2)      ops->untrans_byte_2_zz(out, scr, size, size, center);
        else if (es == 4) ops->untrans_byte_4_zz(out, scr, size, size, center);
        else if (es == 8) ops->untrans_byte_8_zz(out, scr, size, size, center);
    } else {
        if (es == 2)      ops->untrans_byte_2(out, scr, size, size);
        else if (es == 4) ops->untrans_byte_4(out, scr, size, size);
        else if (es == 8) ops->untrans_byte_8(out, scr, size, size);
    }
    free(scr);
}

int main(void) {
    static const size_t elem_sizes[] = {1, 2, 4, 8};
    /* Include multiples of 32768 (4096 plane_stride -> hits VSX 1024B 4K-tiled path!)
       and non-128-multiple sizes (hits <128 scalar tail). */
    static const size_t sizes[] = {
        0, 8, 16, 24, 120, 128, 136, 520, 1024, 2056, 4096, 8192, 32768, 33792, 65536
    };
    /* zz = 0 is the plain transform; the others exercise centre + zigzag. */
    static const struct { int zz; uint64_t center; } modes[] = {
        {0, 0}, {1, 0}, {1, ~0ULL}, {1, 0x7f7f7f7f7f7f7f7fULL},
        {1, 0x8080808080808080ULL}, {1, 0x0123456789abcdefULL}
    };
    size_t checks = 0;
    uint64_t rng = 0xfeedfacecafebeefULL;

    for (size_t ei = 0; ei < sizeof(elem_sizes) / sizeof(elem_sizes[0]); ei++) {
        size_t es = elem_sizes[ei];
        for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
            size_t sz = sizes[si];
            if (sz * es > 524288u) continue;
            size_t bytes = sz * es;
            uint8_t *in  = (uint8_t *)malloc(bytes + 1);
            uint8_t *vo  = (uint8_t *)malloc(bytes + 1);
            uint8_t *so  = (uint8_t *)malloc(bytes + 1);
            uint8_t *vd  = (uint8_t *)malloc(bytes + 1);
            for (size_t i = 0; i < bytes; i++) {
                rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                in[i] = (uint8_t)rng;
            }
            for (size_t mi = 0; mi < sizeof(modes) / sizeof(modes[0]); mi++) {
                const int zz = modes[mi].zz;
                const uint64_t c = modes[mi].center;
                run_strip_encode(&neoshuf_ops_vsx, vo, in, sz, es, zz, c);
                run_strip_encode(&neoshuf_ops_scalar, so, in, sz, es, zz, c);
                if (bytes > 0 && memcmp(vo, so, bytes) != 0) {
                    fprintf(stderr, "FAIL: VSX emu encode mismatch sz=%zu es=%zu zz=%d c=%llx\n",
                            sz, es, zz, (unsigned long long)c);
                    return 1;
                }
                run_strip_decode(&neoshuf_ops_vsx, vd, vo, sz, es, zz, c);
                if (bytes > 0 && memcmp(vd, in, bytes) != 0) {
                    fprintf(stderr, "FAIL: VSX emu decode mismatch sz=%zu es=%zu zz=%d c=%llx\n",
                            sz, es, zz, (unsigned long long)c);
                    return 1;
                }
                checks++;
            }
            free(in); free(vo); free(so); free(vd);
        }
    }
    printf("VSX emulation PASS (%zu checks, plain and centre+zigzag, including 4K-tiled & direct paths)\n", checks);
    return 0;
}
