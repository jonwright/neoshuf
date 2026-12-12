/*
 * Portable C99 scalar reference bitshuffle kernels.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef NEOSHUF_SCALAR_H
#define NEOSHUF_SCALAR_H

#include "neoshuf_internal.h"
#include <string.h>

/* Hacker's Delight 7-3: transpose an 8x8 bit matrix stored as 8 bytes in a uint64_t. */
NSHUF_INLINE uint64_t nshuf_transpose8_u64(uint64_t x) {
    uint64_t t;
    t = (x ^ (x >> 7)) & 0x00aa00aa00aa00aaULL;
    x ^= t ^ (t << 7);
    t = (x ^ (x >> 14)) & 0x0000cccc0000ccccULL;
    x ^= t ^ (t << 14);
    t = (x ^ (x >> 28)) & 0x00000000f0f0f0f0ULL;
    x ^= t ^ (t << 28);
    return x;
}

static inline void nshuf_trans_bit_scalar(uint8_t *NSHUF_RESTRICT out,
                                   const uint8_t *NSHUF_RESTRICT in,
                                   size_t n, size_t plane_stride) {
    const size_t p = n / 8;
    for (size_t i = 0; i < p; i++) {
        uint64_t a;
        memcpy(&a, in + i * 8, 8);
        uint64_t x = nshuf_transpose8_u64(a);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            out[b * plane_stride + i] = (uint8_t)(x >> (8 * b));
    }
}

static inline void nshuf_untrans_bit_scalar(uint8_t *NSHUF_RESTRICT out,
                                     const uint8_t *NSHUF_RESTRICT in,
                                     size_t n, size_t plane_stride) {
    const size_t p = n / 8;
    for (size_t i = 0; i < p; i++) {
        uint64_t a = 0;
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            a |= (uint64_t)in[b * plane_stride + i] << (8 * b);
        uint64_t x = nshuf_transpose8_u64(a);
        memcpy(out + i * 8, &x, 8);
    }
}

static inline void nshuf_trans_byte_2_scalar(uint8_t *NSHUF_RESTRICT out,
                                      const uint8_t *NSHUF_RESTRICT in,
                                      size_t n, size_t plane_stride) {
    for (size_t i = 0; i < n; i++) {
        out[0 * plane_stride + i] = in[2 * i + 0];
        out[1 * plane_stride + i] = in[2 * i + 1];
    }
}

static inline void nshuf_untrans_byte_2_scalar(uint8_t *NSHUF_RESTRICT out,
                                        const uint8_t *NSHUF_RESTRICT in,
                                        size_t n, size_t plane_stride) {
    for (size_t i = 0; i < n; i++) {
        out[2 * i + 0] = in[0 * plane_stride + i];
        out[2 * i + 1] = in[1 * plane_stride + i];
    }
}

static inline void nshuf_trans_byte_4_scalar(uint8_t *NSHUF_RESTRICT out,
                                      const uint8_t *NSHUF_RESTRICT in,
                                      size_t n, size_t plane_stride) {
    for (size_t i = 0; i < n; i++) {
        out[0 * plane_stride + i] = in[4 * i + 0];
        out[1 * plane_stride + i] = in[4 * i + 1];
        out[2 * plane_stride + i] = in[4 * i + 2];
        out[3 * plane_stride + i] = in[4 * i + 3];
    }
}

static inline void nshuf_untrans_byte_4_scalar(uint8_t *NSHUF_RESTRICT out,
                                        const uint8_t *NSHUF_RESTRICT in,
                                        size_t n, size_t plane_stride) {
    for (size_t i = 0; i < n; i++) {
        out[4 * i + 0] = in[0 * plane_stride + i];
        out[4 * i + 1] = in[1 * plane_stride + i];
        out[4 * i + 2] = in[2 * plane_stride + i];
        out[4 * i + 3] = in[3 * plane_stride + i];
    }
}

static inline void nshuf_trans_byte_8_scalar(uint8_t *NSHUF_RESTRICT out,
                                      const uint8_t *NSHUF_RESTRICT in,
                                      size_t n, size_t plane_stride) {
    for (size_t i = 0; i < n; i++) {
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            out[b * plane_stride + i] = in[8 * i + b];
    }
}

static inline void nshuf_untrans_byte_8_scalar(uint8_t *NSHUF_RESTRICT out,
                                        const uint8_t *NSHUF_RESTRICT in,
                                        size_t n, size_t plane_stride) {
    for (size_t i = 0; i < n; i++) {
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            out[8 * i + b] = in[b * plane_stride + i];
    }
}

NSHUF_INLINE void nshuf_encode_generic(uint8_t *NSHUF_RESTRICT out,
                                 const uint8_t *NSHUF_RESTRICT in,
                                 size_t size, size_t elem_size) {
    const size_t p = size / 8;
    for (size_t off = 0; off < size; off += 8) {
        for (size_t b = 0; b < elem_size; b++) {
            uint8_t buf[8];
            NSHUF_UNROLL(8)
            for (size_t k = 0; k < 8; k++)
                buf[k] = in[(off + k) * elem_size + b];
            uint64_t a;
            memcpy(&a, buf, 8);
            uint64_t x = nshuf_transpose8_u64(a);
            NSHUF_UNROLL(8)
            for (size_t bit = 0; bit < 8; bit++)
                out[(b * 8 + bit) * p + off / 8] = (uint8_t)(x >> (8 * bit));
        }
    }
}

NSHUF_INLINE void nshuf_decode_generic(uint8_t *NSHUF_RESTRICT out,
                                 const uint8_t *NSHUF_RESTRICT in,
                                 size_t size, size_t elem_size) {
    const size_t p = size / 8;
    for (size_t off = 0; off < size; off += 8) {
        for (size_t b = 0; b < elem_size; b++) {
            uint64_t a = 0;
            NSHUF_UNROLL(8)
            for (size_t bit = 0; bit < 8; bit++)
                a |= (uint64_t)in[(b * 8 + bit) * p + off / 8] << (8 * bit);
            uint64_t x = nshuf_transpose8_u64(a);
            NSHUF_UNROLL(8)
            for (size_t k = 0; k < 8; k++)
                out[(off + k) * elem_size + b] = (uint8_t)(x >> (8 * k));
        }
    }
}

/*
 * Centre + zigzag twins of the scalar kernels, written as the reference
 * definition on top of the plain kernels above (which are unchanged).  They
 * also serve the SIMD kernels' scalar tails.
 */
static inline void nshuf_trans_bit_scalar_zz(uint8_t *NSHUF_RESTRICT out,
                                             const uint8_t *NSHUF_RESTRICT in,
                                             size_t n, size_t plane_stride, uint64_t center) {
    uint8_t tmp[256];
    for (size_t off = 0; off < n; off += sizeof(tmp)) {
        const size_t k = n - off < sizeof(tmp) ? n - off : sizeof(tmp);
        nshuf_zz_elems(tmp, in + off, k, 1, center, 0);
        nshuf_trans_bit_scalar(out + off / 8, tmp, k, plane_stride);
    }
}

static inline void nshuf_untrans_bit_scalar_zz(uint8_t *NSHUF_RESTRICT out,
                                               const uint8_t *NSHUF_RESTRICT in,
                                               size_t n, size_t plane_stride, uint64_t center) {
    nshuf_untrans_bit_scalar(out, in, n, plane_stride);
    nshuf_zz_elems(out, out, n, 1, center, 1);
}

#define NSHUF_SCALAR_ZZ_BYTES(name, fn, es)                                     \
    static inline void name##_zz(uint8_t *NSHUF_RESTRICT out,                   \
                                 const uint8_t *NSHUF_RESTRICT in,              \
                                 size_t n, size_t plane_stride, uint64_t center) { \
        fn(out, in, n, es, plane_stride, center);                               \
    }
NSHUF_SCALAR_ZZ_BYTES(nshuf_trans_byte_2_scalar, nshuf_zz_trans_bytes, 2)
NSHUF_SCALAR_ZZ_BYTES(nshuf_untrans_byte_2_scalar, nshuf_zz_untrans_bytes, 2)
NSHUF_SCALAR_ZZ_BYTES(nshuf_trans_byte_4_scalar, nshuf_zz_trans_bytes, 4)
NSHUF_SCALAR_ZZ_BYTES(nshuf_untrans_byte_4_scalar, nshuf_zz_untrans_bytes, 4)
NSHUF_SCALAR_ZZ_BYTES(nshuf_trans_byte_8_scalar, nshuf_zz_trans_bytes, 8)
NSHUF_SCALAR_ZZ_BYTES(nshuf_untrans_byte_8_scalar, nshuf_zz_untrans_bytes, 8)
#undef NSHUF_SCALAR_ZZ_BYTES

#if !defined(NEOSHUF_BUILD_TU_AVX2) && !defined(NEOSHUF_BUILD_TU_AVX512)
static const struct neoshuf_ops neoshuf_ops_scalar = {
    "scalar",
    0,
    nshuf_trans_bit_scalar,
    nshuf_untrans_bit_scalar,
    nshuf_trans_byte_2_scalar,
    nshuf_untrans_byte_2_scalar,
    nshuf_trans_byte_4_scalar,
    nshuf_untrans_byte_4_scalar,
    nshuf_trans_byte_8_scalar,
    nshuf_untrans_byte_8_scalar,
    nshuf_trans_bit_scalar_zz,
    nshuf_untrans_bit_scalar_zz,
    nshuf_trans_byte_2_scalar_zz,
    nshuf_untrans_byte_2_scalar_zz,
    nshuf_trans_byte_4_scalar_zz,
    nshuf_untrans_byte_4_scalar_zz,
    nshuf_trans_byte_8_scalar_zz,
    nshuf_untrans_byte_8_scalar_zz
};
#endif

#endif /* NEOSHUF_SCALAR_H */
