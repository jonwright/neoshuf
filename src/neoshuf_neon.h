/*
 * AArch64 NEON bitshuffle kernels (baseline ARMv8.0-A <arm_neon.h>).
 * No inline assembly, no data-dependent branches; portable across Apple Silicon
 * and 64-bit ARM CPUs.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef NEOSHUF_NEON_H
#define NEOSHUF_NEON_H

#include "neoshuf_scalar.h"

#if defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#include <arm_neon.h>

#define NSHUF_NEON_SWAP(a, b, d, m) do {                         \
    uint8x16_t na_ = vbslq_u8((m), (a), vshlq_n_u8((b), (d)));   \
    uint8x16_t nb_ = vbslq_u8((m), vshrq_n_u8((a), (d)), (b));   \
    (a) = na_;                                                   \
    (b) = nb_;                                                   \
} while (0)

#define NSHUF_NEON_SWAP4(a, b) do { \
    uint8x16_t t_ = (a);            \
    (a) = vsliq_n_u8((a), (b), 4);  \
    (b) = vsriq_n_u8((b), t_, 4);   \
} while (0)

/* Lane-wise 8x8 bit transpose on 8x16 bytes (involution: shared by encode & decode). */
NSHUF_INLINE void nshuf_neon_transpose_bits_8x8(uint8x16_t v[8]) {
    const uint8x16_t m1 = vdupq_n_u8(0x55), m2 = vdupq_n_u8(0x33);
    NSHUF_NEON_SWAP(v[0], v[1], 1, m1); NSHUF_NEON_SWAP(v[2], v[3], 1, m1);
    NSHUF_NEON_SWAP(v[4], v[5], 1, m1); NSHUF_NEON_SWAP(v[6], v[7], 1, m1);
    NSHUF_NEON_SWAP(v[0], v[2], 2, m2); NSHUF_NEON_SWAP(v[1], v[3], 2, m2);
    NSHUF_NEON_SWAP(v[4], v[6], 2, m2); NSHUF_NEON_SWAP(v[5], v[7], 2, m2);
    NSHUF_NEON_SWAP4(v[0], v[4]);       NSHUF_NEON_SWAP4(v[1], v[5]);
    NSHUF_NEON_SWAP4(v[2], v[6]);       NSHUF_NEON_SWAP4(v[3], v[7]);
}

/* 8x16 byte deinterleave: v[k] lane j = input byte 8*j + k (shared by elem=1 & elem=8). */
NSHUF_INLINE void nshuf_neon_deinterleave_8(uint8x16_t v[8]) {
    uint8x16_t a0 = vuzp1q_u8(v[0], v[1]), a1 = vuzp2q_u8(v[0], v[1]);
    uint8x16_t a2 = vuzp1q_u8(v[2], v[3]), a3 = vuzp2q_u8(v[2], v[3]);
    uint8x16_t a4 = vuzp1q_u8(v[4], v[5]), a5 = vuzp2q_u8(v[4], v[5]);
    uint8x16_t a6 = vuzp1q_u8(v[6], v[7]), a7 = vuzp2q_u8(v[6], v[7]);
    uint8x16_t b0 = vuzp1q_u8(a0, a2), b2 = vuzp2q_u8(a0, a2);
    uint8x16_t b1 = vuzp1q_u8(a1, a3), b3 = vuzp2q_u8(a1, a3);
    uint8x16_t b4 = vuzp1q_u8(a4, a6), b6 = vuzp2q_u8(a4, a6);
    uint8x16_t b5 = vuzp1q_u8(a5, a7), b7 = vuzp2q_u8(a5, a7);
    v[0] = vuzp1q_u8(b0, b4); v[4] = vuzp2q_u8(b0, b4);
    v[1] = vuzp1q_u8(b1, b5); v[5] = vuzp2q_u8(b1, b5);
    v[2] = vuzp1q_u8(b2, b6); v[6] = vuzp2q_u8(b2, b6);
    v[3] = vuzp1q_u8(b3, b7); v[7] = vuzp2q_u8(b3, b7);
}

/* Inverse of nshuf_neon_deinterleave_8 (shared by elem=1 & elem=8). */
NSHUF_INLINE void nshuf_neon_interleave_8(uint8x16_t v[8]) {
    uint8x16_t a0 = vzip1q_u8(v[0], v[1]), a1 = vzip2q_u8(v[0], v[1]);
    uint8x16_t a2 = vzip1q_u8(v[2], v[3]), a3 = vzip2q_u8(v[2], v[3]);
    uint8x16_t a4 = vzip1q_u8(v[4], v[5]), a5 = vzip2q_u8(v[4], v[5]);
    uint8x16_t a6 = vzip1q_u8(v[6], v[7]), a7 = vzip2q_u8(v[6], v[7]);
    uint32x4_t b0 = vreinterpretq_u32_u16(vzip1q_u16(vreinterpretq_u16_u8(a0), vreinterpretq_u16_u8(a2)));
    uint32x4_t b1 = vreinterpretq_u32_u16(vzip2q_u16(vreinterpretq_u16_u8(a0), vreinterpretq_u16_u8(a2)));
    uint32x4_t b2 = vreinterpretq_u32_u16(vzip1q_u16(vreinterpretq_u16_u8(a4), vreinterpretq_u16_u8(a6)));
    uint32x4_t b3 = vreinterpretq_u32_u16(vzip2q_u16(vreinterpretq_u16_u8(a4), vreinterpretq_u16_u8(a6)));
    uint32x4_t b4 = vreinterpretq_u32_u16(vzip1q_u16(vreinterpretq_u16_u8(a1), vreinterpretq_u16_u8(a3)));
    uint32x4_t b5 = vreinterpretq_u32_u16(vzip2q_u16(vreinterpretq_u16_u8(a1), vreinterpretq_u16_u8(a3)));
    uint32x4_t b6 = vreinterpretq_u32_u16(vzip1q_u16(vreinterpretq_u16_u8(a5), vreinterpretq_u16_u8(a7)));
    uint32x4_t b7 = vreinterpretq_u32_u16(vzip2q_u16(vreinterpretq_u16_u8(a5), vreinterpretq_u16_u8(a7)));
    v[0] = vreinterpretq_u8_u32(vzip1q_u32(b0, b2)); v[1] = vreinterpretq_u8_u32(vzip2q_u32(b0, b2));
    v[2] = vreinterpretq_u8_u32(vzip1q_u32(b1, b3)); v[3] = vreinterpretq_u8_u32(vzip2q_u32(b1, b3));
    v[4] = vreinterpretq_u8_u32(vzip1q_u32(b4, b6)); v[5] = vreinterpretq_u8_u32(vzip2q_u32(b4, b6));
    v[6] = vreinterpretq_u8_u32(vzip1q_u32(b5, b7)); v[7] = vreinterpretq_u8_u32(vzip2q_u32(b5, b7));
}

/*
 * Centre + zigzag on 16 bytes viewed as es-byte elements (1, 2, 4, 8):
 * nshuf_zz_enc_neon after a load, nshuf_zz_dec_neon before a store (see
 * nshuf_zz_enc / nshuf_zz_dec).  Identity when zz == 0; zz and es are constants
 * at every call site.
 */
NSHUF_INLINE uint8x16_t nshuf_zz_enc_neon(int zz, size_t es, uint8x16_t x, uint64_t c) {
    if (!zz)
        return x;
    switch (es) {
    case 1: {
        const uint8x16_t d = vsubq_u8(x, vdupq_n_u8((uint8_t)c));
        return veorq_u8(vaddq_u8(d, d), vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(d), 7)));
    }
    case 2: {
        const uint16x8_t d = vsubq_u16(vreinterpretq_u16_u8(x), vdupq_n_u16((uint16_t)c));
        return vreinterpretq_u8_u16(veorq_u16(vaddq_u16(d, d),
                                              vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(d), 15))));
    }
    case 4: {
        const uint32x4_t d = vsubq_u32(vreinterpretq_u32_u8(x), vdupq_n_u32((uint32_t)c));
        return vreinterpretq_u8_u32(veorq_u32(vaddq_u32(d, d),
                                              vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(d), 31))));
    }
    default: {
        const uint64x2_t d = vsubq_u64(vreinterpretq_u64_u8(x), vdupq_n_u64(c));
        return vreinterpretq_u8_u64(veorq_u64(vaddq_u64(d, d),
                                              vreinterpretq_u64_s64(vshrq_n_s64(vreinterpretq_s64_u64(d), 63))));
    }
    }
}

NSHUF_INLINE uint8x16_t nshuf_zz_dec_neon(int zz, size_t es, uint8x16_t z, uint64_t c) {
    if (!zz)
        return z;
    switch (es) {
    case 1: {
        const uint8x16_t s = vreinterpretq_u8_s8(vshrq_n_s8(vreinterpretq_s8_u8(vshlq_n_u8(z, 7)), 7));
        return vaddq_u8(veorq_u8(vshrq_n_u8(z, 1), s), vdupq_n_u8((uint8_t)c));
    }
    case 2: {
        const uint16x8_t w = vreinterpretq_u16_u8(z);
        const uint16x8_t s = vreinterpretq_u16_s16(vshrq_n_s16(vreinterpretq_s16_u16(vshlq_n_u16(w, 15)), 15));
        return vreinterpretq_u8_u16(vaddq_u16(veorq_u16(vshrq_n_u16(w, 1), s), vdupq_n_u16((uint16_t)c)));
    }
    case 4: {
        const uint32x4_t w = vreinterpretq_u32_u8(z);
        const uint32x4_t s = vreinterpretq_u32_s32(vshrq_n_s32(vreinterpretq_s32_u32(vshlq_n_u32(w, 31)), 31));
        return vreinterpretq_u8_u32(vaddq_u32(veorq_u32(vshrq_n_u32(w, 1), s), vdupq_n_u32((uint32_t)c)));
    }
    default: {
        const uint64x2_t w = vreinterpretq_u64_u8(z);
        const uint64x2_t s = vreinterpretq_u64_s64(vshrq_n_s64(vreinterpretq_s64_u64(vshlq_n_u64(w, 63)), 63));
        return vreinterpretq_u8_u64(vaddq_u64(veorq_u64(vshrq_n_u64(w, 1), s), vdupq_n_u64(c)));
    }
    }
}

/*
 * vld2q_u8 / vld4q_u8 / vst2q_u8 / vst4q_u8 with centre + zigzag: the
 * structure loads split elements into byte planes, so with zz the elements are
 * loaded whole, transformed, and split with vuzp (vzip on the store side).
 */
NSHUF_INLINE uint8x16x2_t nshuf_neon_ld2(int zz, const uint8_t *p, uint64_t c) {
    if (!zz)
        return vld2q_u8(p);
    const uint8x16_t a = nshuf_zz_enc_neon(1, 2, vld1q_u8(p), c);
    const uint8x16_t b = nshuf_zz_enc_neon(1, 2, vld1q_u8(p + 16), c);
    const uint8x16x2_t r = {{vuzp1q_u8(a, b), vuzp2q_u8(a, b)}};
    return r;
}

NSHUF_INLINE uint8x16x4_t nshuf_neon_ld4(int zz, const uint8_t *p, uint64_t c) {
    if (!zz)
        return vld4q_u8(p);
    uint8x16_t a[4];
    NSHUF_UNROLL(4)
    for (size_t k = 0; k < 4; k++)
        a[k] = nshuf_zz_enc_neon(1, 4, vld1q_u8(p + 16 * k), c);
    const uint8x16_t e0 = vuzp1q_u8(a[0], a[1]), o0 = vuzp2q_u8(a[0], a[1]);
    const uint8x16_t e1 = vuzp1q_u8(a[2], a[3]), o1 = vuzp2q_u8(a[2], a[3]);
    const uint8x16x4_t r = {{vuzp1q_u8(e0, e1), vuzp1q_u8(o0, o1),
                             vuzp2q_u8(e0, e1), vuzp2q_u8(o0, o1)}};
    return r;
}

NSHUF_INLINE void nshuf_neon_st2(int zz, uint8_t *p, uint8x16x2_t v, uint64_t c) {
    if (!zz) {
        vst2q_u8(p, v);
        return;
    }
    vst1q_u8(p,      nshuf_zz_dec_neon(1, 2, vzip1q_u8(v.val[0], v.val[1]), c));
    vst1q_u8(p + 16, nshuf_zz_dec_neon(1, 2, vzip2q_u8(v.val[0], v.val[1]), c));
}

NSHUF_INLINE void nshuf_neon_st4(int zz, uint8_t *p, uint8x16x4_t v, uint64_t c) {
    if (!zz) {
        vst4q_u8(p, v);
        return;
    }
    const uint16x8_t lo01 = vreinterpretq_u16_u8(vzip1q_u8(v.val[0], v.val[1]));
    const uint16x8_t hi01 = vreinterpretq_u16_u8(vzip2q_u8(v.val[0], v.val[1]));
    const uint16x8_t lo23 = vreinterpretq_u16_u8(vzip1q_u8(v.val[2], v.val[3]));
    const uint16x8_t hi23 = vreinterpretq_u16_u8(vzip2q_u8(v.val[2], v.val[3]));
    vst1q_u8(p,      nshuf_zz_dec_neon(1, 4, vreinterpretq_u8_u16(vzip1q_u16(lo01, lo23)), c));
    vst1q_u8(p + 16, nshuf_zz_dec_neon(1, 4, vreinterpretq_u8_u16(vzip2q_u16(lo01, lo23)), c));
    vst1q_u8(p + 32, nshuf_zz_dec_neon(1, 4, vreinterpretq_u8_u16(vzip1q_u16(hi01, hi23)), c));
    vst1q_u8(p + 48, nshuf_zz_dec_neon(1, 4, vreinterpretq_u8_u16(vzip2q_u16(hi01, hi23)), c));
}

NSHUF_INLINE void nshuf_trans_bit_neon_impl(uint8_t *NSHUF_RESTRICT out,
                                            const uint8_t *NSHUF_RESTRICT in,
                                            size_t n, size_t plane_stride,
                                            int zz, uint64_t center) {
    if (n >= 128) {
        size_t i = 0;
        for (;;) {
            uint8x16_t v[8];
            NSHUF_UNROLL(8)
            for (size_t k = 0; k < 8; k++)
                v[k] = nshuf_zz_enc_neon(zz, 1, vld1q_u8(in + i + 16 * k), center);
            nshuf_neon_deinterleave_8(v);
            nshuf_neon_transpose_bits_8x8(v);
            NSHUF_UNROLL(8)
            for (size_t b = 0; b < 8; b++)
                vst1q_u8(out + b * plane_stride + i / 8, v[b]);
            i += 128;
            if (i + 128 <= n)
                continue;
            if (i == n)
                return;
            i = n - 128;
        }
    }
    NSHUF_ZZ_CALL(nshuf_trans_bit_scalar, out, in, n, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(static, nshuf_trans_bit_neon)

NSHUF_INLINE void nshuf_untrans_bit_neon_impl(uint8_t *NSHUF_RESTRICT out,
                                              const uint8_t *NSHUF_RESTRICT in,
                                              size_t n, size_t plane_stride,
                                              int zz, uint64_t center) {
    if (n >= 128) {
        size_t i = 0;
        for (;;) {
            uint8x16_t v[8];
            NSHUF_UNROLL(8)
            for (size_t b = 0; b < 8; b++)
                v[b] = vld1q_u8(in + b * plane_stride + i / 8);
            nshuf_neon_transpose_bits_8x8(v);
            nshuf_neon_interleave_8(v);
            NSHUF_UNROLL(8)
            for (size_t k = 0; k < 8; k++)
                vst1q_u8(out + i + 16 * k, nshuf_zz_dec_neon(zz, 1, v[k], center));
            i += 128;
            if (i + 128 <= n)
                continue;
            if (i == n)
                return;
            i = n - 128;
        }
    }
    NSHUF_ZZ_CALL(nshuf_untrans_bit_scalar, out, in, n, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(static, nshuf_untrans_bit_neon)

NSHUF_INLINE void nshuf_trans_byte_2_neon_impl(uint8_t *NSHUF_RESTRICT out,
                                               const uint8_t *NSHUF_RESTRICT in,
                                               size_t n, size_t plane_stride,
                                               int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        uint8x16x2_t a = nshuf_neon_ld2(zz, in + 2 * i + 0, center),  b = nshuf_neon_ld2(zz, in + 2 * i + 32, center);
        uint8x16x2_t c = nshuf_neon_ld2(zz, in + 2 * i + 64, center), d = nshuf_neon_ld2(zz, in + 2 * i + 96, center);
        vst1q_u8(out + 0 * plane_stride + i + 0,  a.val[0]);
        vst1q_u8(out + 0 * plane_stride + i + 16, b.val[0]);
        vst1q_u8(out + 0 * plane_stride + i + 32, c.val[0]);
        vst1q_u8(out + 0 * plane_stride + i + 48, d.val[0]);
        vst1q_u8(out + 1 * plane_stride + i + 0,  a.val[1]);
        vst1q_u8(out + 1 * plane_stride + i + 16, b.val[1]);
        vst1q_u8(out + 1 * plane_stride + i + 32, c.val[1]);
        vst1q_u8(out + 1 * plane_stride + i + 48, d.val[1]);
    }
    for (; i + 16 <= n; i += 16) {
        uint8x16x2_t a = nshuf_neon_ld2(zz, in + 2 * i, center);
        vst1q_u8(out + 0 * plane_stride + i, a.val[0]);
        vst1q_u8(out + 1 * plane_stride + i, a.val[1]);
    }
    if (zz) {
        nshuf_zz_trans_bytes(out + i, in + 2 * i, n - i, 2, plane_stride, center);
        return;
    }
    for (; i < n; i++) {
        out[0 * plane_stride + i] = in[2 * i + 0];
        out[1 * plane_stride + i] = in[2 * i + 1];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_trans_byte_2_neon)

NSHUF_INLINE void nshuf_untrans_byte_2_neon_impl(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride,
                                                 int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint8x16x2_t a = {{vld1q_u8(in + 0 * plane_stride + i),
                           vld1q_u8(in + 1 * plane_stride + i)}};
        uint8x16x2_t b = {{vld1q_u8(in + 0 * plane_stride + i + 16),
                           vld1q_u8(in + 1 * plane_stride + i + 16)}};
        nshuf_neon_st2(zz, out + 2 * i, a, center);
        nshuf_neon_st2(zz, out + 2 * i + 32, b, center);
    }
    for (; i + 16 <= n; i += 16) {
        uint8x16x2_t a = {{vld1q_u8(in + 0 * plane_stride + i),
                           vld1q_u8(in + 1 * plane_stride + i)}};
        nshuf_neon_st2(zz, out + 2 * i, a, center);
    }
    if (zz) {
        nshuf_zz_untrans_bytes(out + 2 * i, in + i, n - i, 2, plane_stride, center);
        return;
    }
    for (; i < n; i++) {
        out[2 * i + 0] = in[0 * plane_stride + i];
        out[2 * i + 1] = in[1 * plane_stride + i];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_untrans_byte_2_neon)

NSHUF_INLINE void nshuf_trans_byte_4_neon_impl(uint8_t *NSHUF_RESTRICT out,
                                               const uint8_t *NSHUF_RESTRICT in,
                                               size_t n, size_t plane_stride,
                                               int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16x4_t a = nshuf_neon_ld4(zz, in + 4 * i, center);
        NSHUF_UNROLL(4)
        for (size_t b = 0; b < 4; b++)
            vst1q_u8(out + b * plane_stride + i, a.val[b]);
    }
    if (zz) {
        nshuf_zz_trans_bytes(out + i, in + 4 * i, n - i, 4, plane_stride, center);
        return;
    }
    for (; i < n; i++) {
        NSHUF_UNROLL(4)
        for (size_t b = 0; b < 4; b++)
            out[b * plane_stride + i] = in[4 * i + b];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_trans_byte_4_neon)

NSHUF_INLINE void nshuf_untrans_byte_4_neon_impl(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride,
                                                 int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16x4_t a = {{vld1q_u8(in + 0 * plane_stride + i),
                           vld1q_u8(in + 1 * plane_stride + i),
                           vld1q_u8(in + 2 * plane_stride + i),
                           vld1q_u8(in + 3 * plane_stride + i)}};
        nshuf_neon_st4(zz, out + 4 * i, a, center);
    }
    if (zz) {
        nshuf_zz_untrans_bytes(out + 4 * i, in + i, n - i, 4, plane_stride, center);
        return;
    }
    for (; i < n; i++) {
        NSHUF_UNROLL(4)
        for (size_t b = 0; b < 4; b++)
            out[4 * i + b] = in[b * plane_stride + i];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_untrans_byte_4_neon)

NSHUF_INLINE void nshuf_trans_byte_8_neon_impl(uint8_t *NSHUF_RESTRICT out,
                                               const uint8_t *NSHUF_RESTRICT in,
                                               size_t n, size_t plane_stride,
                                               int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v[8];
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            v[k] = nshuf_zz_enc_neon(zz, 8, vld1q_u8(in + 8 * i + 16 * k), center);
        nshuf_neon_deinterleave_8(v);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            vst1q_u8(out + b * plane_stride + i, v[b]);
    }
    if (zz) {
        nshuf_zz_trans_bytes(out + i, in + 8 * i, n - i, 8, plane_stride, center);
        return;
    }
    for (; i < n; i++) {
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            out[b * plane_stride + i] = in[8 * i + b];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_trans_byte_8_neon)

NSHUF_INLINE void nshuf_untrans_byte_8_neon_impl(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride,
                                                 int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v[8];
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            v[b] = vld1q_u8(in + b * plane_stride + i);
        nshuf_neon_interleave_8(v);
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            vst1q_u8(out + 8 * i + 16 * k, nshuf_zz_dec_neon(zz, 8, v[k], center));
    }
    if (zz) {
        nshuf_zz_untrans_bytes(out + 8 * i, in + i, n - i, 8, plane_stride, center);
        return;
    }
    for (; i < n; i++) {
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            out[8 * i + b] = in[b * plane_stride + i];
    }
}
NSHUF_KERNEL_PAIR(static, nshuf_untrans_byte_8_neon)

#undef NSHUF_NEON_SWAP
#undef NSHUF_NEON_SWAP4

static const struct neoshuf_ops neoshuf_ops_neon = {
    "neon",
    0,
    nshuf_trans_bit_neon,
    nshuf_untrans_bit_neon,
    nshuf_trans_byte_2_neon,
    nshuf_untrans_byte_2_neon,
    nshuf_trans_byte_4_neon,
    nshuf_untrans_byte_4_neon,
    nshuf_trans_byte_8_neon,
    nshuf_untrans_byte_8_neon,
    nshuf_trans_bit_neon_zz,
    nshuf_untrans_bit_neon_zz,
    nshuf_trans_byte_2_neon_zz,
    nshuf_untrans_byte_2_neon_zz,
    nshuf_trans_byte_4_neon_zz,
    nshuf_untrans_byte_4_neon_zz,
    nshuf_trans_byte_8_neon_zz,
    nshuf_untrans_byte_8_neon_zz
};

#define NEOSHUF_HAVE_NEON 1
#else
#define NEOSHUF_HAVE_NEON 0
#endif

#endif /* NEOSHUF_NEON_H */
