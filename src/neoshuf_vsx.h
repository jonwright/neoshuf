/*
 * POWER8 / POWER9 little-endian (ppc64le) VSX / AltiVec bitshuffle kernels.
 *
 * Uses portable <altivec.h> vector intrinsics only (no inline assembly and no
 * libc header includes so cross-compilation with -ffreestanding succeeds).
 * Guarded by (ppc64le && __VSX__) or NEOSHUF_VSX_EMU for host differential tests.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef NEOSHUF_VSX_H
#define NEOSHUF_VSX_H

#include "neoshuf_internal.h"

#if (defined(__powerpc64__) && defined(__LITTLE_ENDIAN__) && defined(__VSX__) && \
     defined(__POWER8_VECTOR__)) || defined(NEOSHUF_VSX_EMU)

#ifndef NEOSHUF_VSX_EMU
#include <altivec.h>
#undef vector
#undef pixel
#undef bool
typedef __vector unsigned char  nshuf_v16u8;
typedef __vector signed char    nshuf_v16i8;
typedef __vector unsigned short nshuf_v8u16;
typedef __vector signed short   nshuf_v8i16;
typedef __vector unsigned int   nshuf_v4u32;
typedef __vector signed int     nshuf_v4i32;
typedef __vector unsigned long long nshuf_v2u64;
typedef __vector signed long long   nshuf_v2i64;
#endif

NSHUF_INLINE nshuf_v16u8 nshuf_vsx_ld(const uint8_t *p) {
    return vec_xl(0, (const unsigned char *)p);
}

NSHUF_INLINE void nshuf_vsx_st(nshuf_v16u8 v, uint8_t *p) {
    vec_xst(v, 0, (unsigned char *)p);
}

/*
 * Centre + zigzag on 16 bytes viewed as es-byte elements (1, 2, 4, 8):
 * nshuf_zz_enc_vsx after a load, nshuf_zz_dec_vsx before a store (see
 * nshuf_zz_enc / nshuf_zz_dec).  Identity when zz == 0; zz and es are constants
 * at every call site.  Plain C vector operators (little-endian lanes).
 */
NSHUF_INLINE nshuf_v16u8 nshuf_zz_enc_vsx(int zz, size_t es, nshuf_v16u8 x, uint64_t c) {
    if (!zz)
        return x;
    switch (es) {
    case 1: {
        const nshuf_v16u8 d = x - vec_splats((unsigned char)c);
        return (d + d) ^ (nshuf_v16u8)((nshuf_v16i8)d >> 7);
    }
    case 2: {
        const nshuf_v8u16 d = (nshuf_v8u16)x - vec_splats((unsigned short)c);
        return (nshuf_v16u8)((d + d) ^ (nshuf_v8u16)((nshuf_v8i16)d >> 15));
    }
    case 4: {
        const nshuf_v4u32 d = (nshuf_v4u32)x - vec_splats((unsigned int)c);
        return (nshuf_v16u8)((d + d) ^ (nshuf_v4u32)((nshuf_v4i32)d >> 31));
    }
    default: {
        const nshuf_v2u64 d = (nshuf_v2u64)x - vec_splats((unsigned long long)c);
        return (nshuf_v16u8)((d + d) ^ (nshuf_v2u64)((nshuf_v2i64)d >> 63));
    }
    }
}

NSHUF_INLINE nshuf_v16u8 nshuf_zz_dec_vsx(int zz, size_t es, nshuf_v16u8 z, uint64_t c) {
    if (!zz)
        return z;
    switch (es) {
    case 1:
        return ((z >> 1) ^ (nshuf_v16u8)((nshuf_v16i8)(z << 7) >> 7)) + vec_splats((unsigned char)c);
    case 2: {
        const nshuf_v8u16 w = (nshuf_v8u16)z;
        return (nshuf_v16u8)(((w >> 1) ^ (nshuf_v8u16)((nshuf_v8i16)(w << 15) >> 15)) +
                             vec_splats((unsigned short)c));
    }
    case 4: {
        const nshuf_v4u32 w = (nshuf_v4u32)z;
        return (nshuf_v16u8)(((w >> 1) ^ (nshuf_v4u32)((nshuf_v4i32)(w << 31) >> 31)) +
                             vec_splats((unsigned int)c));
    }
    default: {
        const nshuf_v2u64 w = (nshuf_v2u64)z;
        return (nshuf_v16u8)(((w >> 1) ^ (nshuf_v2u64)((nshuf_v2i64)(w << 63) >> 63)) +
                             vec_splats((unsigned long long)c));
    }
    }
}

/* Note: vec_sel(a, b, m) selects bit from b if m==1 else a. */
#define NSHUF_VSX_SWAP(a, b, s, m) do {                    \
    nshuf_v16u8 na_ = vec_sel(vec_sl((b), (s)), (a), (m)); \
    nshuf_v16u8 nb_ = vec_sel((b), vec_sr((a), (s)), (m)); \
    (a) = na_;                                             \
    (b) = nb_;                                             \
} while (0)

/* Lane-wise 8x8 bit transpose on 8x16 bytes (involution: shared by encode & decode). */
NSHUF_INLINE void nshuf_vsx_transpose_bits_8x8(nshuf_v16u8 v[8]) {
    const nshuf_v16u8 s1 = vec_splats((unsigned char)1), m1 = vec_splats((unsigned char)0x55);
    const nshuf_v16u8 s2 = vec_splats((unsigned char)2), m2 = vec_splats((unsigned char)0x33);
    const nshuf_v16u8 s4 = vec_splats((unsigned char)4), m4 = vec_splats((unsigned char)0x0f);
    NSHUF_VSX_SWAP(v[0], v[1], s1, m1); NSHUF_VSX_SWAP(v[2], v[3], s1, m1);
    NSHUF_VSX_SWAP(v[4], v[5], s1, m1); NSHUF_VSX_SWAP(v[6], v[7], s1, m1);
    NSHUF_VSX_SWAP(v[0], v[2], s2, m2); NSHUF_VSX_SWAP(v[1], v[3], s2, m2);
    NSHUF_VSX_SWAP(v[4], v[6], s2, m2); NSHUF_VSX_SWAP(v[5], v[7], s2, m2);
    NSHUF_VSX_SWAP(v[0], v[4], s4, m4); NSHUF_VSX_SWAP(v[1], v[5], s4, m4);
    NSHUF_VSX_SWAP(v[2], v[6], s4, m4); NSHUF_VSX_SWAP(v[3], v[7], s4, m4);
}

#define NSHUF_VSX_PACK_PAIR(x, y, s8, ev, od) do {                   \
    (ev) = vec_pack((nshuf_v8u16)(x), (nshuf_v8u16)(y));             \
    (od) = vec_pack(vec_sr((nshuf_v8u16)(x), (s8)),                  \
                    vec_sr((nshuf_v8u16)(y), (s8)));                 \
} while (0)

/* 8x16 byte deinterleave using vpkuhum/vsrh (avoids multi-stage vec_perm fusion spills). */
NSHUF_INLINE void nshuf_vsx_deinterleave_8(nshuf_v16u8 v[8]) {
    const nshuf_v8u16 s8 = vec_splats((unsigned short)8);
    nshuf_v16u8 a0, a1, a2, a3, a4, a5, a6, a7;
    nshuf_v16u8 b0, b1, b2, b3, b4, b5, b6, b7;
    NSHUF_VSX_PACK_PAIR(v[0], v[1], s8, a0, a1);
    NSHUF_VSX_PACK_PAIR(v[2], v[3], s8, a2, a3);
    NSHUF_VSX_PACK_PAIR(v[4], v[5], s8, a4, a5);
    NSHUF_VSX_PACK_PAIR(v[6], v[7], s8, a6, a7);
    NSHUF_VSX_PACK_PAIR(a0,   a2,   s8, b0, b2);
    NSHUF_VSX_PACK_PAIR(a1,   a3,   s8, b1, b3);
    NSHUF_VSX_PACK_PAIR(a4,   a6,   s8, b4, b6);
    NSHUF_VSX_PACK_PAIR(a5,   a7,   s8, b5, b7);
    NSHUF_VSX_PACK_PAIR(b0,   b4,   s8, v[0], v[4]);
    NSHUF_VSX_PACK_PAIR(b1,   b5,   s8, v[1], v[5]);
    NSHUF_VSX_PACK_PAIR(b2,   b6,   s8, v[2], v[6]);
    NSHUF_VSX_PACK_PAIR(b3,   b7,   s8, v[3], v[7]);
}

/* Stage-1 byte-pair merge via vec_unpackh/l + vec_sel so LLVM keeps native merge trees. */
NSHUF_INLINE void nshuf_vsx_merge_u8_pair(nshuf_v16u8 x, nshuf_v16u8 y,
                                          nshuf_v8u16 s8, nshuf_v8u16 mask_lo,
                                          nshuf_v8u16 *lo, nshuf_v8u16 *hi) {
    nshuf_v8u16 xl = (nshuf_v8u16)vec_unpackh((nshuf_v16i8)x);
    nshuf_v8u16 yl = (nshuf_v8u16)vec_unpackh((nshuf_v16i8)y);
    nshuf_v8u16 xh = (nshuf_v8u16)vec_unpackl((nshuf_v16i8)x);
    nshuf_v8u16 yh = (nshuf_v8u16)vec_unpackl((nshuf_v16i8)y);
    *lo = vec_sel(vec_sl(yl, s8), xl, mask_lo);
    *hi = vec_sel(vec_sl(yh, s8), xh, mask_lo);
}

/* Inverse of nshuf_vsx_deinterleave_8. */
NSHUF_INLINE void nshuf_vsx_interleave_8(nshuf_v16u8 v[8]) {
    const nshuf_v8u16 s8 = vec_splats((unsigned short)8);
    const nshuf_v8u16 m  = vec_splats((unsigned short)0x00ff);
    nshuf_v8u16 a0, a1, a2, a3, a4, a5, a6, a7;
    nshuf_vsx_merge_u8_pair(v[0], v[1], s8, m, &a0, &a1);
    nshuf_vsx_merge_u8_pair(v[2], v[3], s8, m, &a2, &a3);
    nshuf_vsx_merge_u8_pair(v[4], v[5], s8, m, &a4, &a5);
    nshuf_vsx_merge_u8_pair(v[6], v[7], s8, m, &a6, &a7);
    nshuf_v4u32 b0 = (nshuf_v4u32)vec_mergeh(a0, a2), b1 = (nshuf_v4u32)vec_mergel(a0, a2);
    nshuf_v4u32 b2 = (nshuf_v4u32)vec_mergeh(a4, a6), b3 = (nshuf_v4u32)vec_mergel(a4, a6);
    nshuf_v4u32 b4 = (nshuf_v4u32)vec_mergeh(a1, a3), b5 = (nshuf_v4u32)vec_mergel(a1, a3);
    nshuf_v4u32 b6 = (nshuf_v4u32)vec_mergeh(a5, a7), b7 = (nshuf_v4u32)vec_mergel(a5, a7);
    v[0] = (nshuf_v16u8)vec_mergeh(b0, b2); v[1] = (nshuf_v16u8)vec_mergel(b0, b2);
    v[2] = (nshuf_v16u8)vec_mergeh(b1, b3); v[3] = (nshuf_v16u8)vec_mergel(b1, b3);
    v[4] = (nshuf_v16u8)vec_mergeh(b4, b6); v[5] = (nshuf_v16u8)vec_mergel(b4, b6);
    v[6] = (nshuf_v16u8)vec_mergeh(b5, b7); v[7] = (nshuf_v16u8)vec_mergel(b5, b7);
}

NSHUF_INLINE uint64_t nshuf_vsx_transpose8_u64(uint64_t x) {
    uint64_t t;
    t = (x ^ (x >> 7)) & 0x00aa00aa00aa00aaULL;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000cccc0000ccccULL;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000f0f0f0f0ULL;
    x ^= t ^ (t << 28);
    return x;
}

NSHUF_INLINE void nshuf_vsx_trans_bit_direct_impl(uint8_t *NSHUF_RESTRICT out,
                                                  const uint8_t *NSHUF_RESTRICT in,
                                                  size_t n, size_t plane_stride,
                                                  int zz, uint64_t center) {
    size_t i = 0;
    NSHUF_NO_UNROLL
    for (; n - i >= 128; i += 128) {
        nshuf_v16u8 v[8];
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            v[k] = nshuf_zz_enc_vsx(zz, 1, nshuf_vsx_ld(in + i + 16 * k), center);
        nshuf_vsx_deinterleave_8(v);
        nshuf_vsx_transpose_bits_8x8(v);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            nshuf_vsx_st(v[b], out + b * plane_stride + i / 8);
    }
    const uint8_t *in_tail = in + i;
    uint8_t *out_tail = out + i / 8;
    const size_t rem_q = (n - i) / 8;
    uint8_t zz_tail[128];
    if (zz) {
        nshuf_zz_elems(zz_tail, in_tail, n - i, 1, center, 0);
        in_tail = zz_tail;
    }
    NSHUF_NO_UNROLL
    for (size_t q = 0; q < rem_q; q++) {
        uint64_t a = 0;
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            a |= (uint64_t)in_tail[k] << (8 * k);
        in_tail += 8;
        uint64_t x = nshuf_vsx_transpose8_u64(a);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            out_tail[b * plane_stride + q] = (uint8_t)(x >> (8 * b));
    }
}
NSHUF_KERNEL_PAIR(NSHUF_NOINLINE static, nshuf_vsx_trans_bit_direct)

NSHUF_INLINE void nshuf_vsx_untrans_bit_direct_impl(uint8_t *NSHUF_RESTRICT out,
                                                    const uint8_t *NSHUF_RESTRICT in,
                                                    size_t n, size_t plane_stride,
                                                    int zz, uint64_t center) {
    size_t i = 0;
    NSHUF_NO_UNROLL
    for (; n - i >= 128; i += 128) {
        nshuf_v16u8 v[8];
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            v[b] = nshuf_vsx_ld(in + b * plane_stride + i / 8);
        nshuf_vsx_transpose_bits_8x8(v);
        nshuf_vsx_interleave_8(v);
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            nshuf_vsx_st(nshuf_zz_dec_vsx(zz, 1, v[k], center), out + i + 16 * k);
    }
    uint8_t *out_tail = out + i;
    const uint8_t *in_tail = in + i / 8;
    const size_t rem_q = (n - i) / 8;
    NSHUF_NO_UNROLL
    for (size_t q = 0; q < rem_q; q++) {
        uint64_t a = 0;
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            a |= (uint64_t)in_tail[b * plane_stride + q] << (8 * b);
        uint64_t x = nshuf_vsx_transpose8_u64(a);
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            out_tail[k] = (uint8_t)(x >> (8 * k));
        out_tail += 8;
    }
    if (zz)
        nshuf_zz_elems(out + i, out + i, n - i, 1, center, 1);
}
NSHUF_KERNEL_PAIR(NSHUF_NOINLINE static, nshuf_vsx_untrans_bit_direct)

/* POWER9 L1D is 32 KiB 8-way with 128B lines (4K aliasing stride); tile 1024B -> 8x128B. */
NSHUF_INLINE void nshuf_vsx_trans_bit_tiled_impl(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride,
                                                 int zz, uint64_t center) {
    NSHUF_ALIGN64 uint8_t tile[8][128];
    size_t i = 0;
    for (; n - i >= 1024; i += 1024) {
        NSHUF_ZZ_CALL(nshuf_vsx_trans_bit_direct, &tile[0][0], in + i, 1024, 128, zz, center);
        for (size_t b = 0; b < 8; b++) {
            NSHUF_UNROLL(8)
            for (size_t c = 0; c < 128; c += 16)
                nshuf_vsx_st(nshuf_vsx_ld(tile[b] + c), out + b * plane_stride + i / 8 + c);
        }
    }
    if (i < n)
        NSHUF_ZZ_CALL(nshuf_vsx_trans_bit_direct, out + i / 8, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_NOINLINE static, nshuf_vsx_trans_bit_tiled)

NSHUF_INLINE void nshuf_vsx_untrans_bit_tiled_impl(uint8_t *NSHUF_RESTRICT out,
                                                   const uint8_t *NSHUF_RESTRICT in,
                                                   size_t n, size_t plane_stride,
                                                   int zz, uint64_t center) {
    NSHUF_ALIGN64 uint8_t tile[8][128];
    size_t i = 0;
    for (; n - i >= 1024; i += 1024) {
        for (size_t b = 0; b < 8; b++) {
            NSHUF_UNROLL(8)
            for (size_t c = 0; c < 128; c += 16)
                nshuf_vsx_st(nshuf_vsx_ld(in + b * plane_stride + i / 8 + c), tile[b] + c);
        }
        NSHUF_ZZ_CALL(nshuf_vsx_untrans_bit_direct, out + i, &tile[0][0], 1024, 128, zz, center);
    }
    if (i < n)
        NSHUF_ZZ_CALL(nshuf_vsx_untrans_bit_direct, out + i, in + i / 8, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_NOINLINE static, nshuf_vsx_untrans_bit_tiled)

NSHUF_INLINE void nshuf_trans_bit_vsx_impl(uint8_t *NSHUF_RESTRICT out,
                                           const uint8_t *NSHUF_RESTRICT in,
                                           size_t n, size_t plane_stride,
                                           int zz, uint64_t center) {
    if (n >= 1024 && (plane_stride & 4095u) == 0)
        NSHUF_ZZ_CALL(nshuf_vsx_trans_bit_tiled, out, in, n, plane_stride, zz, center);
    else
        NSHUF_ZZ_CALL(nshuf_vsx_trans_bit_direct, out, in, n, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(static, nshuf_trans_bit_vsx)

NSHUF_INLINE void nshuf_untrans_bit_vsx_impl(uint8_t *NSHUF_RESTRICT out,
                                             const uint8_t *NSHUF_RESTRICT in,
                                             size_t n, size_t plane_stride,
                                             int zz, uint64_t center) {
    if (n >= 1024 && (plane_stride & 4095u) == 0)
        NSHUF_ZZ_CALL(nshuf_vsx_untrans_bit_tiled, out, in, n, plane_stride, zz, center);
    else
        NSHUF_ZZ_CALL(nshuf_vsx_untrans_bit_direct, out, in, n, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(static, nshuf_untrans_bit_vsx)

NSHUF_INLINE void nshuf_trans_byte_2_vsx_impl(uint8_t *NSHUF_RESTRICT out,
                                              const uint8_t *NSHUF_RESTRICT in,
                                              size_t n, size_t plane_stride,
                                              int zz, uint64_t center) {
    const nshuf_v8u16 s8 = vec_splats((unsigned short)8);
    size_t i = 0;
    NSHUF_NO_UNROLL
    for (; i + 16 <= n; i += 16) {
        nshuf_v16u8 a0 = nshuf_zz_enc_vsx(zz, 2, nshuf_vsx_ld(in + 2 * i), center);
        nshuf_v16u8 a1 = nshuf_zz_enc_vsx(zz, 2, nshuf_vsx_ld(in + 2 * i + 16), center);
        nshuf_v16u8 ev, od;
        NSHUF_VSX_PACK_PAIR(a0, a1, s8, ev, od);
        nshuf_vsx_st(ev, out + 0 * plane_stride + i);
        nshuf_vsx_st(od, out + 1 * plane_stride + i);
    }
    if (zz) {
        nshuf_zz_trans_bytes(out + i, in + 2 * i, n - i, 2, plane_stride, center);
        return;
    }
    NSHUF_NO_UNROLL
    for (; i < n; i++) {
        out[0 * plane_stride + i] = in[2 * i + 0];
        out[1 * plane_stride + i] = in[2 * i + 1];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_trans_byte_2_vsx)

NSHUF_INLINE void nshuf_untrans_byte_2_vsx_impl(uint8_t *NSHUF_RESTRICT out,
                                                const uint8_t *NSHUF_RESTRICT in,
                                                size_t n, size_t plane_stride,
                                                int zz, uint64_t center) {
    size_t i = 0;
    NSHUF_NO_UNROLL
    for (; i + 16 <= n; i += 16) {
        nshuf_v16u8 p0 = nshuf_vsx_ld(in + 0 * plane_stride + i);
        nshuf_v16u8 p1 = nshuf_vsx_ld(in + 1 * plane_stride + i);
        nshuf_vsx_st(nshuf_zz_dec_vsx(zz, 2, vec_mergeh(p0, p1), center), out + 2 * i + 0);
        nshuf_vsx_st(nshuf_zz_dec_vsx(zz, 2, vec_mergel(p0, p1), center), out + 2 * i + 16);
    }
    if (zz) {
        nshuf_zz_untrans_bytes(out + 2 * i, in + i, n - i, 2, plane_stride, center);
        return;
    }
    NSHUF_NO_UNROLL
    for (; i < n; i++) {
        out[2 * i + 0] = in[0 * plane_stride + i];
        out[2 * i + 1] = in[1 * plane_stride + i];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_untrans_byte_2_vsx)

NSHUF_INLINE void nshuf_trans_byte_4_vsx_impl(uint8_t *NSHUF_RESTRICT out,
                                              const uint8_t *NSHUF_RESTRICT in,
                                              size_t n, size_t plane_stride,
                                              int zz, uint64_t center) {
    const nshuf_v8u16 s8 = vec_splats((unsigned short)8);
    size_t i = 0;
    NSHUF_NO_UNROLL
    for (; i + 16 <= n; i += 16) {
        nshuf_v16u8 a0 = nshuf_zz_enc_vsx(zz, 4, nshuf_vsx_ld(in + 4 * i + 0), center);
        nshuf_v16u8 a1 = nshuf_zz_enc_vsx(zz, 4, nshuf_vsx_ld(in + 4 * i + 16), center);
        nshuf_v16u8 a2 = nshuf_zz_enc_vsx(zz, 4, nshuf_vsx_ld(in + 4 * i + 32), center);
        nshuf_v16u8 a3 = nshuf_zz_enc_vsx(zz, 4, nshuf_vsx_ld(in + 4 * i + 48), center);
        nshuf_v16u8 t0, t1, t2, t3, p0, p1, p2, p3;
        NSHUF_VSX_PACK_PAIR(a0, a1, s8, t0, t1);
        NSHUF_VSX_PACK_PAIR(a2, a3, s8, t2, t3);
        NSHUF_VSX_PACK_PAIR(t0, t2, s8, p0, p2);
        NSHUF_VSX_PACK_PAIR(t1, t3, s8, p1, p3);
        nshuf_vsx_st(p0, out + 0 * plane_stride + i);
        nshuf_vsx_st(p1, out + 1 * plane_stride + i);
        nshuf_vsx_st(p2, out + 2 * plane_stride + i);
        nshuf_vsx_st(p3, out + 3 * plane_stride + i);
    }
    if (zz) {
        nshuf_zz_trans_bytes(out + i, in + 4 * i, n - i, 4, plane_stride, center);
        return;
    }
    NSHUF_NO_UNROLL
    for (; i < n; i++) {
        NSHUF_UNROLL(4)
        for (size_t b = 0; b < 4; b++)
            out[b * plane_stride + i] = in[4 * i + b];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_trans_byte_4_vsx)

NSHUF_INLINE void nshuf_untrans_byte_4_vsx_impl(uint8_t *NSHUF_RESTRICT out,
                                                const uint8_t *NSHUF_RESTRICT in,
                                                size_t n, size_t plane_stride,
                                                int zz, uint64_t center) {
    size_t i = 0;
    NSHUF_NO_UNROLL
    for (; i + 16 <= n; i += 16) {
        nshuf_v16u8 p0 = nshuf_vsx_ld(in + 0 * plane_stride + i);
        nshuf_v16u8 p1 = nshuf_vsx_ld(in + 1 * plane_stride + i);
        nshuf_v16u8 p2 = nshuf_vsx_ld(in + 2 * plane_stride + i);
        nshuf_v16u8 p3 = nshuf_vsx_ld(in + 3 * plane_stride + i);
        nshuf_v8u16 u0 = (nshuf_v8u16)vec_mergeh(p0, p1);
        nshuf_v8u16 u1 = (nshuf_v8u16)vec_mergel(p0, p1);
        nshuf_v8u16 u2 = (nshuf_v8u16)vec_mergeh(p2, p3);
        nshuf_v8u16 u3 = (nshuf_v8u16)vec_mergel(p2, p3);
        nshuf_vsx_st(nshuf_zz_dec_vsx(zz, 4, (nshuf_v16u8)vec_mergeh(u0, u2), center), out + 4 * i + 0);
        nshuf_vsx_st(nshuf_zz_dec_vsx(zz, 4, (nshuf_v16u8)vec_mergel(u0, u2), center), out + 4 * i + 16);
        nshuf_vsx_st(nshuf_zz_dec_vsx(zz, 4, (nshuf_v16u8)vec_mergeh(u1, u3), center), out + 4 * i + 32);
        nshuf_vsx_st(nshuf_zz_dec_vsx(zz, 4, (nshuf_v16u8)vec_mergel(u1, u3), center), out + 4 * i + 48);
    }
    if (zz) {
        nshuf_zz_untrans_bytes(out + 4 * i, in + i, n - i, 4, plane_stride, center);
        return;
    }
    NSHUF_NO_UNROLL
    for (; i < n; i++) {
        NSHUF_UNROLL(4)
        for (size_t b = 0; b < 4; b++)
            out[4 * i + b] = in[b * plane_stride + i];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_untrans_byte_4_vsx)

NSHUF_INLINE void nshuf_trans_byte_8_vsx_impl(uint8_t *NSHUF_RESTRICT out,
                                              const uint8_t *NSHUF_RESTRICT in,
                                              size_t n, size_t plane_stride,
                                              int zz, uint64_t center) {
    size_t i = 0;
    NSHUF_NO_UNROLL
    for (; i + 16 <= n; i += 16) {
        nshuf_v16u8 v[8];
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            v[k] = nshuf_zz_enc_vsx(zz, 8, nshuf_vsx_ld(in + 8 * i + 16 * k), center);
        nshuf_vsx_deinterleave_8(v);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            nshuf_vsx_st(v[b], out + b * plane_stride + i);
    }
    if (zz) {
        nshuf_zz_trans_bytes(out + i, in + 8 * i, n - i, 8, plane_stride, center);
        return;
    }
    NSHUF_NO_UNROLL
    for (; i < n; i++) {
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            out[b * plane_stride + i] = in[8 * i + b];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_trans_byte_8_vsx)

NSHUF_INLINE void nshuf_untrans_byte_8_vsx_impl(uint8_t *NSHUF_RESTRICT out,
                                                const uint8_t *NSHUF_RESTRICT in,
                                                size_t n, size_t plane_stride,
                                                int zz, uint64_t center) {
    size_t i = 0;
    NSHUF_NO_UNROLL
    for (; i + 16 <= n; i += 16) {
        nshuf_v16u8 v[8];
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            v[b] = nshuf_vsx_ld(in + b * plane_stride + i);
        nshuf_vsx_interleave_8(v);
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            nshuf_vsx_st(nshuf_zz_dec_vsx(zz, 8, v[k], center), out + 8 * i + 16 * k);
    }
    if (zz) {
        nshuf_zz_untrans_bytes(out + 8 * i, in + i, n - i, 8, plane_stride, center);
        return;
    }
    NSHUF_NO_UNROLL
    for (; i < n; i++) {
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            out[8 * i + b] = in[b * plane_stride + i];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_untrans_byte_8_vsx)

#undef NSHUF_VSX_SWAP
#undef NSHUF_VSX_PACK_PAIR

static const struct neoshuf_ops neoshuf_ops_vsx = {
    "vsx",
    0,
    nshuf_trans_bit_vsx,
    nshuf_untrans_bit_vsx,
    nshuf_trans_byte_2_vsx,
    nshuf_untrans_byte_2_vsx,
    nshuf_trans_byte_4_vsx,
    nshuf_untrans_byte_4_vsx,
    nshuf_trans_byte_8_vsx,
    nshuf_untrans_byte_8_vsx,
    nshuf_trans_bit_vsx_zz,
    nshuf_untrans_bit_vsx_zz,
    nshuf_trans_byte_2_vsx_zz,
    nshuf_untrans_byte_2_vsx_zz,
    nshuf_trans_byte_4_vsx_zz,
    nshuf_untrans_byte_4_vsx_zz,
    nshuf_trans_byte_8_vsx_zz,
    nshuf_untrans_byte_8_vsx_zz
};

#define NEOSHUF_HAVE_VSX 1
#else
#define NEOSHUF_HAVE_VSX 0
#endif

#endif /* NEOSHUF_VSX_H */
