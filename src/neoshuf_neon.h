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

static void nshuf_trans_bit_neon(uint8_t *NSHUF_RESTRICT out,
                                 const uint8_t *NSHUF_RESTRICT in,
                                 size_t n, size_t plane_stride) {
    if (n >= 128) {
        size_t i = 0;
        for (;;) {
            uint8x16_t v[8];
            NSHUF_UNROLL(8)
            for (size_t k = 0; k < 8; k++)
                v[k] = vld1q_u8(in + i + 16 * k);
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
    nshuf_trans_bit_scalar(out, in, n, plane_stride);
}

static void nshuf_untrans_bit_neon(uint8_t *NSHUF_RESTRICT out,
                                   const uint8_t *NSHUF_RESTRICT in,
                                   size_t n, size_t plane_stride) {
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
                vst1q_u8(out + i + 16 * k, v[k]);
            i += 128;
            if (i + 128 <= n)
                continue;
            if (i == n)
                return;
            i = n - 128;
        }
    }
    nshuf_untrans_bit_scalar(out, in, n, plane_stride);
}

static void nshuf_trans_byte_2_neon(uint8_t *NSHUF_RESTRICT out,
                                    const uint8_t *NSHUF_RESTRICT in,
                                    size_t n, size_t plane_stride) {
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        uint8x16x2_t a = vld2q_u8(in + 2 * i + 0),  b = vld2q_u8(in + 2 * i + 32);
        uint8x16x2_t c = vld2q_u8(in + 2 * i + 64), d = vld2q_u8(in + 2 * i + 96);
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
        uint8x16x2_t a = vld2q_u8(in + 2 * i);
        vst1q_u8(out + 0 * plane_stride + i, a.val[0]);
        vst1q_u8(out + 1 * plane_stride + i, a.val[1]);
    }
    for (; i < n; i++) {
        out[0 * plane_stride + i] = in[2 * i + 0];
        out[1 * plane_stride + i] = in[2 * i + 1];
    }
}

static void nshuf_untrans_byte_2_neon(uint8_t *NSHUF_RESTRICT out,
                                      const uint8_t *NSHUF_RESTRICT in,
                                      size_t n, size_t plane_stride) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        uint8x16x2_t a = {{vld1q_u8(in + 0 * plane_stride + i),
                           vld1q_u8(in + 1 * plane_stride + i)}};
        uint8x16x2_t b = {{vld1q_u8(in + 0 * plane_stride + i + 16),
                           vld1q_u8(in + 1 * plane_stride + i + 16)}};
        vst2q_u8(out + 2 * i, a);
        vst2q_u8(out + 2 * i + 32, b);
    }
    for (; i + 16 <= n; i += 16) {
        uint8x16x2_t a = {{vld1q_u8(in + 0 * plane_stride + i),
                           vld1q_u8(in + 1 * plane_stride + i)}};
        vst2q_u8(out + 2 * i, a);
    }
    for (; i < n; i++) {
        out[2 * i + 0] = in[0 * plane_stride + i];
        out[2 * i + 1] = in[1 * plane_stride + i];
    }
}

static void nshuf_trans_byte_4_neon(uint8_t *NSHUF_RESTRICT out,
                                    const uint8_t *NSHUF_RESTRICT in,
                                    size_t n, size_t plane_stride) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16x4_t a = vld4q_u8(in + 4 * i);
        NSHUF_UNROLL(4)
        for (size_t b = 0; b < 4; b++)
            vst1q_u8(out + b * plane_stride + i, a.val[b]);
    }
    for (; i < n; i++) {
        NSHUF_UNROLL(4)
        for (size_t b = 0; b < 4; b++)
            out[b * plane_stride + i] = in[4 * i + b];
    }
}

static void nshuf_untrans_byte_4_neon(uint8_t *NSHUF_RESTRICT out,
                                      const uint8_t *NSHUF_RESTRICT in,
                                      size_t n, size_t plane_stride) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16x4_t a = {{vld1q_u8(in + 0 * plane_stride + i),
                           vld1q_u8(in + 1 * plane_stride + i),
                           vld1q_u8(in + 2 * plane_stride + i),
                           vld1q_u8(in + 3 * plane_stride + i)}};
        vst4q_u8(out + 4 * i, a);
    }
    for (; i < n; i++) {
        NSHUF_UNROLL(4)
        for (size_t b = 0; b < 4; b++)
            out[4 * i + b] = in[b * plane_stride + i];
    }
}

static void nshuf_trans_byte_8_neon(uint8_t *NSHUF_RESTRICT out,
                                    const uint8_t *NSHUF_RESTRICT in,
                                    size_t n, size_t plane_stride) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v[8];
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            v[k] = vld1q_u8(in + 8 * i + 16 * k);
        nshuf_neon_deinterleave_8(v);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            vst1q_u8(out + b * plane_stride + i, v[b]);
    }
    for (; i < n; i++) {
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            out[b * plane_stride + i] = in[8 * i + b];
    }
}

static void nshuf_untrans_byte_8_neon(uint8_t *NSHUF_RESTRICT out,
                                      const uint8_t *NSHUF_RESTRICT in,
                                      size_t n, size_t plane_stride) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        uint8x16_t v[8];
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            v[b] = vld1q_u8(in + b * plane_stride + i);
        nshuf_neon_interleave_8(v);
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            vst1q_u8(out + 8 * i + 16 * k, v[k]);
    }
    for (; i < n; i++) {
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            out[8 * i + b] = in[b * plane_stride + i];
    }
}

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
    nshuf_untrans_byte_8_neon
};

#define NEOSHUF_HAVE_NEON 1
#else
#define NEOSHUF_HAVE_NEON 0
#endif

#endif /* NEOSHUF_NEON_H */
