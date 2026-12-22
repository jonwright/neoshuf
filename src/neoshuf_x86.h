/*
 * x86 / x86-64 SIMD bitshuffle kernels:
 *   - AVX-512VBMI + GFNI (single-vpermb + 8x8 qword cache-line tiling, 512-bit byte xpose)
 *   - AVX-512BW          (8x8 qword cache-line tiling, 512-bit byte xpose for 2/4B)
 *   - AVX2 + GFNI        (gf2p8affineqb + 512B tiling, 256-bit byte xpose for 2/4/8B)
 *   - AVX2               (512B tiling, 256-bit byte xpose for 2/4/8B)
 *   - SSE2               (128B/64B kernels + 128-bit byte xpose)
 *
 * Portions derived from kalcutter/bitshuffle (kcb):
 *   Copyright (c) 2023 Kal Conley (licensed under MIT OR Apache-2.0; used under MIT).
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef NEOSHUF_X86_H
#define NEOSHUF_X86_H

#include "neoshuf_scalar.h"

#if defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64)
#include <immintrin.h>

#if defined(__GNUC__) || defined(__clang__)
/* Per-function targets in multi-TU builds too: each TU is compiled only for
 * its lowest tier (-mavx2, or AVX-512F/BW/VL), and GFNI / VBMI are enabled
 * only on the functions of the tier that needs them.  A TU-wide -mgfni would
 * let the compiler use GFNI in the plain AVX2 kernels (recent clang lowers
 * vXi8 shifts to gf2p8affineqb), which then fault on AVX2 CPUs without GFNI;
 * likewise -mavx512vbmi in the AVX-512BW kernels. */
#define NSHUF_TARGET(x) __attribute__((target(x)))
#if (defined(__clang__) && __clang_major__ >= 8) || \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 8)
#define NEOSHUF_HAVE_AVX512VBMI_GFNI 1
#define NEOSHUF_HAVE_AVX2_GFNI 1
#else
#define NEOSHUF_HAVE_AVX512VBMI_GFNI 0
#define NEOSHUF_HAVE_AVX2_GFNI 0
#endif
#if (defined(__clang__) && __clang_major__ >= 6) || \
    (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 6)
#define NEOSHUF_HAVE_AVX512BW 1
#else
#define NEOSHUF_HAVE_AVX512BW 0
#endif
#define NEOSHUF_HAVE_AVX2 1
#define NEOSHUF_HAVE_SSE2 1
#else
/* MSVC or other non-GNU compilers */
#define NSHUF_TARGET(x)
#if defined(NEOSHUF_MULTI_TU)
#if defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2) || defined(_M_IX86)
#define NEOSHUF_HAVE_SSE2 1
#else
#define NEOSHUF_HAVE_SSE2 0
#endif
#if defined(_MSC_VER) && _MSC_VER >= 1800
#define NEOSHUF_HAVE_AVX2 1
#else
#define NEOSHUF_HAVE_AVX2 0
#endif
#if defined(_MSC_VER) && _MSC_VER >= 1910
#define NEOSHUF_HAVE_AVX512BW 1
#else
#define NEOSHUF_HAVE_AVX512BW 0
#endif
#if defined(_MSC_VER) && _MSC_VER >= 1924
#define NEOSHUF_HAVE_AVX2_GFNI 1
#define NEOSHUF_HAVE_AVX512VBMI_GFNI 1
#else
#define NEOSHUF_HAVE_AVX2_GFNI 0
#define NEOSHUF_HAVE_AVX512VBMI_GFNI 0
#endif
#else
#if defined(__AVX512VBMI__) && defined(__AVX512VL__) && defined(__GFNI__)
#define NEOSHUF_HAVE_AVX512VBMI_GFNI 1
#else
#define NEOSHUF_HAVE_AVX512VBMI_GFNI 0
#endif
#if defined(__AVX512BW__) && defined(__AVX512VL__)
#define NEOSHUF_HAVE_AVX512BW 1
#else
#define NEOSHUF_HAVE_AVX512BW 0
#endif
#if defined(__AVX2__) && defined(__GFNI__)
#define NEOSHUF_HAVE_AVX2_GFNI 1
#else
#define NEOSHUF_HAVE_AVX2_GFNI 0
#endif
#if defined(__AVX2__)
#define NEOSHUF_HAVE_AVX2 1
#else
#define NEOSHUF_HAVE_AVX2 0
#endif
#if defined(__SSE2__) || defined(_M_X64) || (defined(_M_IX86_FP) && _M_IX86_FP >= 2) || defined(__AVX__)
#define NEOSHUF_HAVE_SSE2 1
#else
#define NEOSHUF_HAVE_SSE2 0
#endif
#endif /* NEOSHUF_MULTI_TU */
#endif /* __GNUC__ || __clang__ */

#if defined(NEOSHUF_MULTI_TU)
#define NSHUF_OPS_DECL const struct neoshuf_ops
#if NEOSHUF_HAVE_SSE2
extern const struct neoshuf_ops neoshuf_ops_sse2;
#endif
#if NEOSHUF_HAVE_AVX2
extern const struct neoshuf_ops neoshuf_ops_avx2;
#endif
#if NEOSHUF_HAVE_AVX2_GFNI
extern const struct neoshuf_ops neoshuf_ops_avx2_gfni;
#endif
#if NEOSHUF_HAVE_AVX512BW
extern const struct neoshuf_ops neoshuf_ops_avx512bw;
#endif
#if NEOSHUF_HAVE_AVX512VBMI_GFNI
extern const struct neoshuf_ops neoshuf_ops_avx512vbmi_gfni;
#endif
#if defined(NEOSHUF_BUILD_TU_AVX512)
#define NEOSHUF_EMIT_SSE2 0
#define NEOSHUF_EMIT_AVX2 0
#define NEOSHUF_EMIT_AVX2_GFNI 0
#define NEOSHUF_EMIT_AVX512BW NEOSHUF_HAVE_AVX512BW
#define NEOSHUF_EMIT_AVX512VBMI_GFNI NEOSHUF_HAVE_AVX512VBMI_GFNI
#elif defined(NEOSHUF_BUILD_TU_AVX2)
#define NEOSHUF_EMIT_SSE2 0
#define NEOSHUF_EMIT_AVX2 NEOSHUF_HAVE_AVX2
#define NEOSHUF_EMIT_AVX2_GFNI NEOSHUF_HAVE_AVX2_GFNI
#define NEOSHUF_EMIT_AVX512BW 0
#define NEOSHUF_EMIT_AVX512VBMI_GFNI 0
#else
#define NEOSHUF_EMIT_SSE2 NEOSHUF_HAVE_SSE2
#define NEOSHUF_EMIT_AVX2 0
#define NEOSHUF_EMIT_AVX2_GFNI 0
#define NEOSHUF_EMIT_AVX512BW 0
#define NEOSHUF_EMIT_AVX512VBMI_GFNI 0
#endif
#define NSHUF_CALL_SSE2(fn, o, i, n, p, zz, c) \
    ((zz) ? neoshuf_ops_sse2.fn##_zz((o), (i), (n), (p), (c)) : neoshuf_ops_sse2.fn((o), (i), (n), (p)))
#define NSHUF_CALL_AVX2(fn, o, i, n, p, zz, c) \
    ((zz) ? neoshuf_ops_avx2.fn##_zz((o), (i), (n), (p), (c)) : neoshuf_ops_avx2.fn((o), (i), (n), (p)))
#else
#define NSHUF_OPS_DECL static const struct neoshuf_ops
#define NEOSHUF_EMIT_SSE2 NEOSHUF_HAVE_SSE2
#define NEOSHUF_EMIT_AVX2 NEOSHUF_HAVE_AVX2
#define NEOSHUF_EMIT_AVX2_GFNI NEOSHUF_HAVE_AVX2_GFNI
#define NEOSHUF_EMIT_AVX512BW NEOSHUF_HAVE_AVX512BW
#define NEOSHUF_EMIT_AVX512VBMI_GFNI NEOSHUF_HAVE_AVX512VBMI_GFNI
#define NSHUF_CALL_SSE2(fn, o, i, n, p, zz, c) NSHUF_ZZ_CALL(nshuf_##fn##_sse2, o, i, n, p, zz, c)
#define NSHUF_CALL_AVX2(fn, o, i, n, p, zz, c) NSHUF_ZZ_CALL(nshuf_##fn##_avx2, o, i, n, p, zz, c)
#endif

#if defined(_MSC_VER)
#define NSHUF_X86_OPT_BARRIER(v) ((void)0)
#else
#define NSHUF_X86_OPT_BARRIER(v) __asm__("" : "+x"(v))
#endif

NSHUF_INLINE uint16_t nshuf_load16(const void *p) {
    uint16_t v; memcpy(&v, p, 2); return v;
}
NSHUF_INLINE uint32_t nshuf_load32(const void *p) {
    uint32_t v; memcpy(&v, p, 4); return v;
}
NSHUF_INLINE uint64_t nshuf_load64(const void *p) {
    uint64_t v; memcpy(&v, p, 8); return v;
}
NSHUF_INLINE void nshuf_store16(void *p, uint16_t v) { memcpy(p, &v, 2); }
NSHUF_INLINE void nshuf_store32(void *p, uint32_t v) { memcpy(p, &v, 4); }
NSHUF_INLINE void nshuf_store64(void *p, uint64_t v) { memcpy(p, &v, 8); }

#define NSHUF_MM256_COMBINE(lo, hi) \
    _mm256_inserti128_si256(_mm256_castsi128_si256(lo), (hi), 1)

/* =========================================================================
 * SSE2 kernels (baseline x86 / x86-64)
 * ========================================================================= */
#if NEOSHUF_EMIT_SSE2

/*
 * Centre + zigzag on lanes of `es` bytes (1, 2, 4, 8): nshuf_zz_enc_* after a
 * load, nshuf_zz_dec_* before a store (see nshuf_zz_enc / nshuf_zz_dec).
 * Identity when zz == 0; zz and es are constants at every call site.
 */
NSHUF_TARGET("sse2")
NSHUF_INLINE __m128i nshuf_zz_enc_sse2(int zz, size_t es, __m128i x, uint64_t c) {
    __m128i d;
    if (!zz)
        return x;
    switch (es) {
    case 1:
        d = _mm_sub_epi8(x, _mm_set1_epi8((char)c));
        return _mm_xor_si128(_mm_add_epi8(d, d), _mm_cmpgt_epi8(_mm_setzero_si128(), d));
    case 2:
        d = _mm_sub_epi16(x, _mm_set1_epi16((short)c));
        return _mm_xor_si128(_mm_add_epi16(d, d), _mm_srai_epi16(d, 15));
    case 4:
        d = _mm_sub_epi32(x, _mm_set1_epi32((int)c));
        return _mm_xor_si128(_mm_add_epi32(d, d), _mm_srai_epi32(d, 31));
    default:
        d = _mm_sub_epi64(x, _mm_set1_epi64x((long long)c));
        return _mm_xor_si128(_mm_add_epi64(d, d), _mm_shuffle_epi32(_mm_srai_epi32(d, 31), 0xf5));
    }
}

NSHUF_TARGET("sse2")
NSHUF_INLINE __m128i nshuf_zz_dec_sse2(int zz, size_t es, __m128i z, uint64_t c) {
    const __m128i zero = _mm_setzero_si128();
    if (!zz)
        return z;
    switch (es) {
    case 1:
        z = _mm_xor_si128(_mm_and_si128(_mm_srli_epi16(z, 1), _mm_set1_epi8(0x7f)),
                          _mm_sub_epi8(zero, _mm_and_si128(z, _mm_set1_epi8(1))));
        return _mm_add_epi8(z, _mm_set1_epi8((char)c));
    case 2:
        z = _mm_xor_si128(_mm_srli_epi16(z, 1), _mm_srai_epi16(_mm_slli_epi16(z, 15), 15));
        return _mm_add_epi16(z, _mm_set1_epi16((short)c));
    case 4:
        z = _mm_xor_si128(_mm_srli_epi32(z, 1), _mm_srai_epi32(_mm_slli_epi32(z, 31), 31));
        return _mm_add_epi32(z, _mm_set1_epi32((int)c));
    default:
        z = _mm_xor_si128(_mm_srli_epi64(z, 1), _mm_sub_epi64(zero, _mm_and_si128(z, _mm_set1_epi64x(1))));
        return _mm_add_epi64(z, _mm_set1_epi64x((long long)c));
    }
}

/*
 * In-register encode bit transpose, or pmovmskb with a skewed ring near 4 KiB
 * strides.  The first needs 16 xmm: with the 8 of 32-bit mode it is slower than
 * pmovmskb on Zen 4.
 */
#if defined(__x86_64__) || defined(_M_X64)
#define NSHUF_SSE2_16_REGS 1
#else
#define NSHUF_SSE2_16_REGS 0
#endif

#if NSHUF_SSE2_16_REGS
/* Swap the bits of a selected by m << s with the bits of b selected by m. */
#define NSHUF_BITSWAP_SSE2(a, b, s, m)                                         \
    do {                                                                       \
        const __m128i t_ = _mm_and_si128(_mm_xor_si128(_mm_srli_epi64((a), (s)), (b)), (m)); \
        (b) = _mm_xor_si128((b), t_);                                          \
        (a) = _mm_xor_si128((a), _mm_slli_epi64(t_, (s)));                     \
    } while (0)

/*
 * Bit-transpose 128 input bytes: z[b] = 16 bytes of plane b.  The pmovmskb loop
 * below makes 64 two-byte stores for this, and its speed on Zen 4 changed by 15%
 * with the address of the loop.
 */
NSHUF_TARGET("sse2")
NSHUF_INLINE void nshuf_trans_bit_128_sse2(__m128i z[8], const uint8_t *in,
                                           int zz, uint64_t center) {
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i m2 = _mm_set1_epi8(0x33);
    const __m128i m1 = _mm_set1_epi8(0x55);
    __m128i t[8];

    NSHUF_UNROLL(8)
    for (size_t k = 0; k < 8; k++)
        z[k] = _mm_loadu_si128((const __m128i *)(in + k * 16));
    if (zz) {
        const __m128i c = _mm_set1_epi8((char)center);
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            z[k] = _mm_sub_epi8(z[k], c);
    }

    /* Four perfect shuffles of the 128 bytes: z[m] = bytes m, m + 8, ... */
    NSHUF_UNROLL(2)
    for (int r = 0; r < 2; r++) {
        NSHUF_UNROLL(4)
        for (size_t k = 0; k < 4; k++) {
            t[2 * k]     = _mm_unpacklo_epi8(z[k], z[k + 4]);
            t[2 * k + 1] = _mm_unpackhi_epi8(z[k], z[k + 4]);
        }
        NSHUF_UNROLL(4)
        for (size_t k = 0; k < 4; k++) {
            z[2 * k]     = _mm_unpacklo_epi8(t[k], t[k + 4]);
            z[2 * k + 1] = _mm_unpackhi_epi8(t[k], t[k + 4]);
        }
    }

    /* 8x8 bit transpose across the registers: bit m of z[b] = bit b of byte m. */
    NSHUF_UNROLL(4)
    for (size_t k = 0; k < 4; k++)
        NSHUF_BITSWAP_SSE2(z[k], z[k + 4], 4, m4);
    NSHUF_UNROLL(2)
    for (size_t k = 0; k < 8; k += 4) {
        NSHUF_BITSWAP_SSE2(z[k], z[k + 2], 2, m2);
        NSHUF_BITSWAP_SSE2(z[k + 1], z[k + 3], 2, m2);
    }
    NSHUF_UNROLL(4)
    for (size_t k = 0; k < 8; k += 2)
        NSHUF_BITSWAP_SSE2(z[k], z[k + 1], 1, m1);

    /* Zigzag (d << 1) ^ (d >> 7) on the planes: 0 = sign, b = (b - 1) ^ sign. */
    if (zz) {
        const __m128i sign = z[7];
        NSHUF_UNROLL(7)
        for (size_t b = 7; b > 0; b--)
            z[b] = _mm_xor_si128(z[b - 1], sign);
        z[0] = sign;
    }
}
#endif

NSHUF_TARGET("sse2")
NSHUF_INLINE void nshuf_trans_bit_sse2_block(uint8_t *NSHUF_RESTRICT out,
                                              const uint8_t *NSHUF_RESTRICT in,
                                              size_t n, size_t plane_stride,
                                              int zz, uint64_t center) {
    size_t i = 0;
    const size_t p = n / 8;
#if NSHUF_SSE2_16_REGS
    for (; i + 16 <= p; i += 16) {
        __m128i z[8];
        nshuf_trans_bit_128_sse2(z, in + i * 8, zz, center);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            _mm_storeu_si128((__m128i *)(out + b * plane_stride + i), z[b]);
    }
#endif
    for (; i + 2 <= p; i += 2) {
        __m128i u = nshuf_zz_enc_sse2(zz, 1, _mm_loadu_si128((const __m128i *)(in + i * 8)), center);
        nshuf_store16(out + 7 * plane_stride + i, (uint16_t)_mm_movemask_epi8(u));
        NSHUF_UNROLL(7)
        for (int b = 6; b >= 0; b--) {
            NSHUF_X86_OPT_BARRIER(u);
            u = _mm_add_epi8(u, u);
            nshuf_store16(out + (size_t)b * plane_stride + i, (uint16_t)_mm_movemask_epi8(u));
        }
    }
    for (; i < p; i++) {
        __m128i u = nshuf_zz_enc_sse2(zz, 1, _mm_loadl_epi64((const __m128i *)(in + i * 8)), center);
        out[7 * plane_stride + i] = (uint8_t)_mm_movemask_epi8(u);
        NSHUF_UNROLL(7)
        for (int b = 6; b >= 0; b--) {
            NSHUF_X86_OPT_BARRIER(u);
            u = _mm_add_epi8(u, u);
            out[(size_t)b * plane_stride + i] = (uint8_t)_mm_movemask_epi8(u);
        }
    }
}

#if !NSHUF_SSE2_16_REGS
NSHUF_TARGET("sse2")
NSHUF_INLINE void nshuf_store_line_sse2(uint8_t *dst, const void *src) {
    const __m128i *s = (const __m128i *)src;
    _mm_storeu_si128((__m128i *)dst,        _mm_load_si128(s));
    _mm_storeu_si128((__m128i *)(dst + 16), _mm_load_si128(s + 1));
    _mm_storeu_si128((__m128i *)(dst + 32), _mm_load_si128(s + 2));
    _mm_storeu_si128((__m128i *)(dst + 48), _mm_load_si128(s + 3));
}

NSHUF_TARGET("sse2")
NSHUF_NOINLINE static void nshuf_trans_bit_sse2_skewed(uint8_t *NSHUF_RESTRICT out,
                                                       const uint8_t *NSHUF_RESTRICT in,
                                                       size_t n, size_t plane_stride,
                                                       int zz, uint64_t center) {
    const size_t h = (size_t)(0u - (uintptr_t)out) & 63u;
    if (h != 0 && (h & 7u) == 0 && n >= (h + 256u) * 8u) {
        nshuf_trans_bit_sse2_block(out, in, h * 8u, plane_stride, zz, center);
        out += h;
        in += h * 8u;
        n -= h * 8u;
    }
    NSHUF_ALIGN64 uint8_t ring[4][8][64];
    const size_t p = n / 8;
    const size_t lines = p / 64;
    for (size_t t = 0; t < lines + 3; t++) {
        if (t < lines)
            nshuf_trans_bit_sse2_block(&ring[t & 3][0][0], in + t * 512, 512, 64, zz, center);
        NSHUF_SKEW_FLUSH(t, lines, nshuf_store_line_sse2(out + b * plane_stride + l * 64, ring[l & 3][b]));
    }
    const size_t done = lines * 64;
    if (done < p)
        nshuf_trans_bit_sse2_block(out + done, in + done * 8, n - done * 8, plane_stride, zz, center);
}
#endif

NSHUF_TARGET("sse2")
NSHUF_INLINE void nshuf_trans_bit_sse2_impl(uint8_t *NSHUF_RESTRICT out,
                                            const uint8_t *NSHUF_RESTRICT in,
                                            size_t n, size_t plane_stride,
                                            int zz, uint64_t center) {
#if !NSHUF_SSE2_16_REGS
    if (NSHUF_UNLIKELY(n >= 2048 && NSHUF_PLANES_SHARE_SETS(plane_stride))) {
        nshuf_trans_bit_sse2_skewed(out, in, n, plane_stride, zz, center);
        return;
    }
#endif
    nshuf_trans_bit_sse2_block(out, in, n, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("sse2") static, nshuf_trans_bit_sse2)

NSHUF_TARGET("sse2")
NSHUF_INLINE void nshuf_untrans_bit_sse2_impl(uint8_t *NSHUF_RESTRICT out,
                                              const uint8_t *NSHUF_RESTRICT in,
                                              size_t n, size_t plane_stride,
                                              int zz, uint64_t center) {
    const size_t p = n / 8;
    const __m128i m0 = _mm_set1_epi64x(0x00aa00aa00aa00aaLL);
    const __m128i m1 = _mm_set1_epi64x(0x0000cccc0000ccccLL);
    const __m128i m2 = _mm_set1_epi64x(0x00000000f0f0f0f0LL);
    size_t i = 0;
    for (; i + 8 <= p; i += 8) {
        const __m128i a0 = _mm_loadl_epi64((const __m128i *)(in + 0 * plane_stride + i));
        const __m128i a1 = _mm_loadl_epi64((const __m128i *)(in + 1 * plane_stride + i));
        const __m128i a2 = _mm_loadl_epi64((const __m128i *)(in + 2 * plane_stride + i));
        const __m128i a3 = _mm_loadl_epi64((const __m128i *)(in + 3 * plane_stride + i));
        const __m128i a4 = _mm_loadl_epi64((const __m128i *)(in + 4 * plane_stride + i));
        const __m128i a5 = _mm_loadl_epi64((const __m128i *)(in + 5 * plane_stride + i));
        const __m128i a6 = _mm_loadl_epi64((const __m128i *)(in + 6 * plane_stride + i));
        const __m128i a7 = _mm_loadl_epi64((const __m128i *)(in + 7 * plane_stride + i));
        __m128i u0 = _mm_unpacklo_epi8(a0, a1);
        __m128i u1 = _mm_unpacklo_epi8(a2, a3);
        __m128i u2 = _mm_unpacklo_epi8(a4, a5);
        __m128i u3 = _mm_unpacklo_epi8(a6, a7);
        __m128i v0 = _mm_unpacklo_epi16(u0, u1);
        __m128i v1 = _mm_unpackhi_epi16(u0, u1);
        __m128i v2 = _mm_unpacklo_epi16(u2, u3);
        __m128i v3 = _mm_unpackhi_epi16(u2, u3);
        u0 = _mm_unpacklo_epi32(v0, v2);
        u1 = _mm_unpackhi_epi32(v0, v2);
        u2 = _mm_unpacklo_epi32(v1, v3);
        u3 = _mm_unpackhi_epi32(v1, v3);
        v0 = _mm_and_si128(_mm_xor_si128(u0, _mm_srli_epi64(u0, 7)), m0);
        v1 = _mm_and_si128(_mm_xor_si128(u1, _mm_srli_epi64(u1, 7)), m0);
        v2 = _mm_and_si128(_mm_xor_si128(u2, _mm_srli_epi64(u2, 7)), m0);
        v3 = _mm_and_si128(_mm_xor_si128(u3, _mm_srli_epi64(u3, 7)), m0);
        u0 = _mm_xor_si128(_mm_xor_si128(u0, _mm_slli_epi64(v0, 7)), v0);
        u1 = _mm_xor_si128(_mm_xor_si128(u1, _mm_slli_epi64(v1, 7)), v1);
        u2 = _mm_xor_si128(_mm_xor_si128(u2, _mm_slli_epi64(v2, 7)), v2);
        u3 = _mm_xor_si128(_mm_xor_si128(u3, _mm_slli_epi64(v3, 7)), v3);
        v0 = _mm_and_si128(_mm_xor_si128(u0, _mm_srli_epi64(u0, 14)), m1);
        v1 = _mm_and_si128(_mm_xor_si128(u1, _mm_srli_epi64(u1, 14)), m1);
        v2 = _mm_and_si128(_mm_xor_si128(u2, _mm_srli_epi64(u2, 14)), m1);
        v3 = _mm_and_si128(_mm_xor_si128(u3, _mm_srli_epi64(u3, 14)), m1);
        u0 = _mm_xor_si128(_mm_xor_si128(u0, _mm_slli_epi64(v0, 14)), v0);
        u1 = _mm_xor_si128(_mm_xor_si128(u1, _mm_slli_epi64(v1, 14)), v1);
        u2 = _mm_xor_si128(_mm_xor_si128(u2, _mm_slli_epi64(v2, 14)), v2);
        u3 = _mm_xor_si128(_mm_xor_si128(u3, _mm_slli_epi64(v3, 14)), v3);
        v0 = _mm_and_si128(_mm_xor_si128(u0, _mm_srli_epi64(u0, 28)), m2);
        v1 = _mm_and_si128(_mm_xor_si128(u1, _mm_srli_epi64(u1, 28)), m2);
        v2 = _mm_and_si128(_mm_xor_si128(u2, _mm_srli_epi64(u2, 28)), m2);
        v3 = _mm_and_si128(_mm_xor_si128(u3, _mm_srli_epi64(u3, 28)), m2);
        u0 = _mm_xor_si128(_mm_xor_si128(u0, _mm_slli_epi64(v0, 28)), v0);
        u1 = _mm_xor_si128(_mm_xor_si128(u1, _mm_slli_epi64(v1, 28)), v1);
        u2 = _mm_xor_si128(_mm_xor_si128(u2, _mm_slli_epi64(v2, 28)), v2);
        u3 = _mm_xor_si128(_mm_xor_si128(u3, _mm_slli_epi64(v3, 28)), v3);
        _mm_storeu_si128((__m128i *)(out + i * 8 + 0),  nshuf_zz_dec_sse2(zz, 1, u0, center));
        _mm_storeu_si128((__m128i *)(out + i * 8 + 16), nshuf_zz_dec_sse2(zz, 1, u1, center));
        _mm_storeu_si128((__m128i *)(out + i * 8 + 32), nshuf_zz_dec_sse2(zz, 1, u2, center));
        _mm_storeu_si128((__m128i *)(out + i * 8 + 48), nshuf_zz_dec_sse2(zz, 1, u3, center));
    }
    if (i < p)
        NSHUF_ZZ_CALL(nshuf_untrans_bit_scalar, out + i * 8, in + i, (p - i) * 8, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("sse2") static, nshuf_untrans_bit_sse2)

NSHUF_TARGET("sse2")
NSHUF_INLINE void nshuf_trans_byte_2_sse2_impl(uint8_t *NSHUF_RESTRICT out,
                                               const uint8_t *NSHUF_RESTRICT in,
                                               size_t n, size_t plane_stride,
                                               int zz, uint64_t center) {
    const __m128i mask = _mm_set1_epi16(0x00ff);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i a0 = nshuf_zz_enc_sse2(zz, 2, _mm_loadu_si128((const __m128i *)(in + i * 2)), center);
        const __m128i a1 = nshuf_zz_enc_sse2(zz, 2, _mm_loadu_si128((const __m128i *)(in + i * 2 + 16)), center);
        _mm_storeu_si128((__m128i *)(out + 0 * plane_stride + i),
                         _mm_packus_epi16(_mm_and_si128(a0, mask), _mm_and_si128(a1, mask)));
        _mm_storeu_si128((__m128i *)(out + 1 * plane_stride + i),
                         _mm_packus_epi16(_mm_srli_epi16(a0, 8), _mm_srli_epi16(a1, 8)));
    }
    if (i + 8 <= n) {
        const __m128i a = nshuf_zz_enc_sse2(zz, 2, _mm_loadu_si128((const __m128i *)(in + i * 2)), center);
        const __m128i u = _mm_packus_epi16(_mm_and_si128(a, mask), _mm_srli_epi16(a, 8));
        _mm_storel_epi64((__m128i *)(out + 0 * plane_stride + i), u);
        _mm_storel_epi64((__m128i *)(out + 1 * plane_stride + i), _mm_srli_si128(u, 8));
        i += 8;
    }
    if (i < n)
        NSHUF_ZZ_CALL(nshuf_trans_byte_2_scalar, out + i, in + i * 2, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("sse2") static, nshuf_trans_byte_2_sse2)

NSHUF_TARGET("sse2")
NSHUF_INLINE void nshuf_untrans_byte_2_sse2_impl(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride,
                                                 int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i a0 = _mm_loadu_si128((const __m128i *)(in + 0 * plane_stride + i));
        const __m128i a1 = _mm_loadu_si128((const __m128i *)(in + 1 * plane_stride + i));
        _mm_storeu_si128((__m128i *)(out + i * 2),      nshuf_zz_dec_sse2(zz, 2, _mm_unpacklo_epi8(a0, a1), center));
        _mm_storeu_si128((__m128i *)(out + i * 2 + 16), nshuf_zz_dec_sse2(zz, 2, _mm_unpackhi_epi8(a0, a1), center));
    }
    if (i + 8 <= n) {
        const __m128i a0 = _mm_loadl_epi64((const __m128i *)(in + 0 * plane_stride + i));
        const __m128i a1 = _mm_loadl_epi64((const __m128i *)(in + 1 * plane_stride + i));
        _mm_storeu_si128((__m128i *)(out + i * 2), nshuf_zz_dec_sse2(zz, 2, _mm_unpacklo_epi8(a0, a1), center));
        i += 8;
    }
    if (i < n)
        NSHUF_ZZ_CALL(nshuf_untrans_byte_2_scalar, out + i * 2, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("sse2") static, nshuf_untrans_byte_2_sse2)

NSHUF_TARGET("sse2")
NSHUF_INLINE void nshuf_trans_byte_4_sse2_impl(uint8_t *NSHUF_RESTRICT out,
                                               const uint8_t *NSHUF_RESTRICT in,
                                               size_t n, size_t plane_stride,
                                               int zz, uint64_t center) {
    const __m128i mask = _mm_set1_epi16(0x00ff);
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i a0 = nshuf_zz_enc_sse2(zz, 4, _mm_loadu_si128((const __m128i *)(in + i * 4 + 0)), center);
        const __m128i a1 = nshuf_zz_enc_sse2(zz, 4, _mm_loadu_si128((const __m128i *)(in + i * 4 + 16)), center);
        const __m128i a2 = nshuf_zz_enc_sse2(zz, 4, _mm_loadu_si128((const __m128i *)(in + i * 4 + 32)), center);
        const __m128i a3 = nshuf_zz_enc_sse2(zz, 4, _mm_loadu_si128((const __m128i *)(in + i * 4 + 48)), center);
        const __m128i u0 = _mm_packus_epi16(_mm_and_si128(a0, mask), _mm_and_si128(a1, mask));
        const __m128i u1 = _mm_packus_epi16(_mm_and_si128(a2, mask), _mm_and_si128(a3, mask));
        const __m128i u2 = _mm_packus_epi16(_mm_srli_epi16(a0, 8),   _mm_srli_epi16(a1, 8));
        const __m128i u3 = _mm_packus_epi16(_mm_srli_epi16(a2, 8),   _mm_srli_epi16(a3, 8));
        _mm_storeu_si128((__m128i *)(out + 0 * plane_stride + i),
                         _mm_packus_epi16(_mm_and_si128(u0, mask), _mm_and_si128(u1, mask)));
        _mm_storeu_si128((__m128i *)(out + 1 * plane_stride + i),
                         _mm_packus_epi16(_mm_and_si128(u2, mask), _mm_and_si128(u3, mask)));
        _mm_storeu_si128((__m128i *)(out + 2 * plane_stride + i),
                         _mm_packus_epi16(_mm_srli_epi16(u0, 8),   _mm_srli_epi16(u1, 8)));
        _mm_storeu_si128((__m128i *)(out + 3 * plane_stride + i),
                         _mm_packus_epi16(_mm_srli_epi16(u2, 8),   _mm_srli_epi16(u3, 8)));
    }
    if (i + 8 <= n) {
        const __m128i a0 = nshuf_zz_enc_sse2(zz, 4, _mm_loadu_si128((const __m128i *)(in + i * 4)), center);
        const __m128i a1 = nshuf_zz_enc_sse2(zz, 4, _mm_loadu_si128((const __m128i *)(in + i * 4 + 16)), center);
        const __m128i u0 = _mm_packus_epi16(_mm_and_si128(a0, mask), _mm_and_si128(a1, mask));
        const __m128i u1 = _mm_packus_epi16(_mm_srli_epi16(a0, 8),   _mm_srli_epi16(a1, 8));
        const __m128i v0 = _mm_packus_epi16(_mm_and_si128(u0, mask), _mm_and_si128(u1, mask));
        const __m128i v1 = _mm_packus_epi16(_mm_srli_epi16(u0, 8),   _mm_srli_epi16(u1, 8));
        _mm_storel_epi64((__m128i *)(out + 0 * plane_stride + i), v0);
        _mm_storel_epi64((__m128i *)(out + 1 * plane_stride + i), _mm_srli_si128(v0, 8));
        _mm_storel_epi64((__m128i *)(out + 2 * plane_stride + i), v1);
        _mm_storel_epi64((__m128i *)(out + 3 * plane_stride + i), _mm_srli_si128(v1, 8));
        i += 8;
    }
    if (i < n)
        NSHUF_ZZ_CALL(nshuf_trans_byte_4_scalar, out + i, in + i * 4, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("sse2") static, nshuf_trans_byte_4_sse2)

NSHUF_TARGET("sse2")
NSHUF_INLINE void nshuf_untrans_byte_4_sse2_impl(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride,
                                                 int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i a0 = _mm_loadu_si128((const __m128i *)(in + 0 * plane_stride + i));
        const __m128i a1 = _mm_loadu_si128((const __m128i *)(in + 1 * plane_stride + i));
        const __m128i a2 = _mm_loadu_si128((const __m128i *)(in + 2 * plane_stride + i));
        const __m128i a3 = _mm_loadu_si128((const __m128i *)(in + 3 * plane_stride + i));
        const __m128i u0 = _mm_unpacklo_epi8(a0, a1), u1 = _mm_unpackhi_epi8(a0, a1);
        const __m128i u2 = _mm_unpacklo_epi8(a2, a3), u3 = _mm_unpackhi_epi8(a2, a3);
        _mm_storeu_si128((__m128i *)(out + i * 4 + 0),  nshuf_zz_dec_sse2(zz, 4, _mm_unpacklo_epi16(u0, u2), center));
        _mm_storeu_si128((__m128i *)(out + i * 4 + 16), nshuf_zz_dec_sse2(zz, 4, _mm_unpackhi_epi16(u0, u2), center));
        _mm_storeu_si128((__m128i *)(out + i * 4 + 32), nshuf_zz_dec_sse2(zz, 4, _mm_unpacklo_epi16(u1, u3), center));
        _mm_storeu_si128((__m128i *)(out + i * 4 + 48), nshuf_zz_dec_sse2(zz, 4, _mm_unpackhi_epi16(u1, u3), center));
    }
    if (i + 8 <= n) {
        const __m128i a0 = _mm_loadl_epi64((const __m128i *)(in + 0 * plane_stride + i));
        const __m128i a1 = _mm_loadl_epi64((const __m128i *)(in + 1 * plane_stride + i));
        const __m128i a2 = _mm_loadl_epi64((const __m128i *)(in + 2 * plane_stride + i));
        const __m128i a3 = _mm_loadl_epi64((const __m128i *)(in + 3 * plane_stride + i));
        const __m128i u0 = _mm_unpacklo_epi8(a0, a1);
        const __m128i u1 = _mm_unpacklo_epi8(a2, a3);
        _mm_storeu_si128((__m128i *)(out + i * 4 + 0),  nshuf_zz_dec_sse2(zz, 4, _mm_unpacklo_epi16(u0, u1), center));
        _mm_storeu_si128((__m128i *)(out + i * 4 + 16), nshuf_zz_dec_sse2(zz, 4, _mm_unpackhi_epi16(u0, u1), center));
        i += 8;
    }
    if (i < n)
        NSHUF_ZZ_CALL(nshuf_untrans_byte_4_scalar, out + i * 4, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("sse2") static, nshuf_untrans_byte_4_sse2)

NSHUF_TARGET("sse2")
NSHUF_INLINE void nshuf_trans_byte_8_sse2_impl(uint8_t *NSHUF_RESTRICT out,
                                               const uint8_t *NSHUF_RESTRICT in,
                                               size_t n, size_t plane_stride,
                                               int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i a0 = nshuf_zz_enc_sse2(zz, 8, _mm_loadu_si128((const __m128i *)(in + i * 8 + 16 * 0)), center);
        const __m128i a1 = nshuf_zz_enc_sse2(zz, 8, _mm_loadu_si128((const __m128i *)(in + i * 8 + 16 * 1)), center);
        const __m128i a2 = nshuf_zz_enc_sse2(zz, 8, _mm_loadu_si128((const __m128i *)(in + i * 8 + 16 * 2)), center);
        const __m128i a3 = nshuf_zz_enc_sse2(zz, 8, _mm_loadu_si128((const __m128i *)(in + i * 8 + 16 * 3)), center);
        const __m128i a4 = nshuf_zz_enc_sse2(zz, 8, _mm_loadu_si128((const __m128i *)(in + i * 8 + 16 * 4)), center);
        const __m128i a5 = nshuf_zz_enc_sse2(zz, 8, _mm_loadu_si128((const __m128i *)(in + i * 8 + 16 * 5)), center);
        const __m128i a6 = nshuf_zz_enc_sse2(zz, 8, _mm_loadu_si128((const __m128i *)(in + i * 8 + 16 * 6)), center);
        const __m128i a7 = nshuf_zz_enc_sse2(zz, 8, _mm_loadu_si128((const __m128i *)(in + i * 8 + 16 * 7)), center);
        __m128i u0 = _mm_unpacklo_epi8(a0, a1), u1 = _mm_unpackhi_epi8(a0, a1);
        __m128i u2 = _mm_unpacklo_epi8(a2, a3), u3 = _mm_unpackhi_epi8(a2, a3);
        __m128i u4 = _mm_unpacklo_epi8(a4, a5), u5 = _mm_unpackhi_epi8(a4, a5);
        __m128i u6 = _mm_unpacklo_epi8(a6, a7), u7 = _mm_unpackhi_epi8(a6, a7);
        __m128i v0 = _mm_unpacklo_epi8(u0, u1), v1 = _mm_unpackhi_epi8(u0, u1);
        __m128i v2 = _mm_unpacklo_epi8(u2, u3), v3 = _mm_unpackhi_epi8(u2, u3);
        __m128i v4 = _mm_unpacklo_epi8(u4, u5), v5 = _mm_unpackhi_epi8(u4, u5);
        __m128i v6 = _mm_unpacklo_epi8(u6, u7), v7 = _mm_unpackhi_epi8(u6, u7);
        u0 = _mm_unpacklo_epi32(v0, v2); u1 = _mm_unpackhi_epi32(v0, v2);
        u2 = _mm_unpacklo_epi32(v1, v3); u3 = _mm_unpackhi_epi32(v1, v3);
        u4 = _mm_unpacklo_epi32(v4, v6); u5 = _mm_unpackhi_epi32(v4, v6);
        u6 = _mm_unpacklo_epi32(v5, v7); u7 = _mm_unpackhi_epi32(v5, v7);
        _mm_storeu_si128((__m128i *)(out + 0 * plane_stride + i), _mm_unpacklo_epi64(u0, u4));
        _mm_storeu_si128((__m128i *)(out + 1 * plane_stride + i), _mm_unpackhi_epi64(u0, u4));
        _mm_storeu_si128((__m128i *)(out + 2 * plane_stride + i), _mm_unpacklo_epi64(u1, u5));
        _mm_storeu_si128((__m128i *)(out + 3 * plane_stride + i), _mm_unpackhi_epi64(u1, u5));
        _mm_storeu_si128((__m128i *)(out + 4 * plane_stride + i), _mm_unpacklo_epi64(u2, u6));
        _mm_storeu_si128((__m128i *)(out + 5 * plane_stride + i), _mm_unpackhi_epi64(u2, u6));
        _mm_storeu_si128((__m128i *)(out + 6 * plane_stride + i), _mm_unpacklo_epi64(u3, u7));
        _mm_storeu_si128((__m128i *)(out + 7 * plane_stride + i), _mm_unpackhi_epi64(u3, u7));
    }
    if (i < n)
        NSHUF_ZZ_CALL(nshuf_trans_byte_8_scalar, out + i, in + i * 8, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("sse2") static, nshuf_trans_byte_8_sse2)

NSHUF_TARGET("sse2")
NSHUF_INLINE void nshuf_untrans_byte_8_sse2_impl(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride,
                                                 int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 16 <= n; i += 16) {
        const __m128i a0 = _mm_loadu_si128((const __m128i *)(in + 0 * plane_stride + i));
        const __m128i a1 = _mm_loadu_si128((const __m128i *)(in + 1 * plane_stride + i));
        const __m128i a2 = _mm_loadu_si128((const __m128i *)(in + 2 * plane_stride + i));
        const __m128i a3 = _mm_loadu_si128((const __m128i *)(in + 3 * plane_stride + i));
        const __m128i a4 = _mm_loadu_si128((const __m128i *)(in + 4 * plane_stride + i));
        const __m128i a5 = _mm_loadu_si128((const __m128i *)(in + 5 * plane_stride + i));
        const __m128i a6 = _mm_loadu_si128((const __m128i *)(in + 6 * plane_stride + i));
        const __m128i a7 = _mm_loadu_si128((const __m128i *)(in + 7 * plane_stride + i));
        __m128i u0 = _mm_unpacklo_epi8(a0, a1), u1 = _mm_unpackhi_epi8(a0, a1);
        __m128i u2 = _mm_unpacklo_epi8(a2, a3), u3 = _mm_unpackhi_epi8(a2, a3);
        __m128i u4 = _mm_unpacklo_epi8(a4, a5), u5 = _mm_unpackhi_epi8(a4, a5);
        __m128i u6 = _mm_unpacklo_epi8(a6, a7), u7 = _mm_unpackhi_epi8(a6, a7);
        const __m128i v0 = _mm_unpacklo_epi16(u0, u2), v1 = _mm_unpackhi_epi16(u0, u2);
        const __m128i v2 = _mm_unpacklo_epi16(u1, u3), v3 = _mm_unpackhi_epi16(u1, u3);
        const __m128i v4 = _mm_unpacklo_epi16(u4, u6), v5 = _mm_unpackhi_epi16(u4, u6);
        const __m128i v6 = _mm_unpacklo_epi16(u5, u7), v7 = _mm_unpackhi_epi16(u5, u7);
        _mm_storeu_si128((__m128i *)(out + i * 8 + 16 * 0), nshuf_zz_dec_sse2(zz, 8, _mm_unpacklo_epi32(v0, v4), center));
        _mm_storeu_si128((__m128i *)(out + i * 8 + 16 * 1), nshuf_zz_dec_sse2(zz, 8, _mm_unpackhi_epi32(v0, v4), center));
        _mm_storeu_si128((__m128i *)(out + i * 8 + 16 * 2), nshuf_zz_dec_sse2(zz, 8, _mm_unpacklo_epi32(v1, v5), center));
        _mm_storeu_si128((__m128i *)(out + i * 8 + 16 * 3), nshuf_zz_dec_sse2(zz, 8, _mm_unpackhi_epi32(v1, v5), center));
        _mm_storeu_si128((__m128i *)(out + i * 8 + 16 * 4), nshuf_zz_dec_sse2(zz, 8, _mm_unpacklo_epi32(v2, v6), center));
        _mm_storeu_si128((__m128i *)(out + i * 8 + 16 * 5), nshuf_zz_dec_sse2(zz, 8, _mm_unpackhi_epi32(v2, v6), center));
        _mm_storeu_si128((__m128i *)(out + i * 8 + 16 * 6), nshuf_zz_dec_sse2(zz, 8, _mm_unpacklo_epi32(v3, v7), center));
        _mm_storeu_si128((__m128i *)(out + i * 8 + 16 * 7), nshuf_zz_dec_sse2(zz, 8, _mm_unpackhi_epi32(v3, v7), center));
    }
    if (i < n)
        NSHUF_ZZ_CALL(nshuf_untrans_byte_8_scalar, out + i * 8, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("sse2") static, nshuf_untrans_byte_8_sse2)

NSHUF_OPS_DECL neoshuf_ops_sse2 = {
    "sse2",
    0,
    nshuf_trans_bit_sse2,
    nshuf_untrans_bit_sse2,
    nshuf_trans_byte_2_sse2,
    nshuf_untrans_byte_2_sse2,
    nshuf_trans_byte_4_sse2,
    nshuf_untrans_byte_4_sse2,
    nshuf_trans_byte_8_sse2,
    nshuf_untrans_byte_8_sse2,
    nshuf_trans_bit_sse2_zz,
    nshuf_untrans_bit_sse2_zz,
    nshuf_trans_byte_2_sse2_zz,
    nshuf_untrans_byte_2_sse2_zz,
    nshuf_trans_byte_4_sse2_zz,
    nshuf_untrans_byte_4_sse2_zz,
    nshuf_trans_byte_8_sse2_zz,
    nshuf_untrans_byte_8_sse2_zz
};
#endif /* NEOSHUF_EMIT_SSE2 */

/* =========================================================================
 * AVX2 kernels (512B tiled bit transpose + 256-bit 2/4/8-byte transpose)
 * ========================================================================= */
#if NEOSHUF_EMIT_AVX2

/*
 * Centre + zigzag on lanes of `es` bytes (1, 2, 4, 8): nshuf_zz_enc_* after a
 * load, nshuf_zz_dec_* before a store (see nshuf_zz_enc / nshuf_zz_dec).
 * Identity when zz == 0; zz and es are constants at every call site.
 */
NSHUF_TARGET("avx2")
NSHUF_INLINE __m256i nshuf_zz_enc_avx2(int zz, size_t es, __m256i x, uint64_t c) {
    __m256i d;
    if (!zz)
        return x;
    switch (es) {
    case 1:
        d = _mm256_sub_epi8(x, _mm256_set1_epi8((char)c));
        return _mm256_xor_si256(_mm256_add_epi8(d, d), _mm256_cmpgt_epi8(_mm256_setzero_si256(), d));
    case 2:
        d = _mm256_sub_epi16(x, _mm256_set1_epi16((short)c));
        return _mm256_xor_si256(_mm256_add_epi16(d, d), _mm256_srai_epi16(d, 15));
    case 4:
        d = _mm256_sub_epi32(x, _mm256_set1_epi32((int)c));
        return _mm256_xor_si256(_mm256_add_epi32(d, d), _mm256_srai_epi32(d, 31));
    default:
        d = _mm256_sub_epi64(x, _mm256_set1_epi64x((long long)c));
        return _mm256_xor_si256(_mm256_add_epi64(d, d), _mm256_shuffle_epi32(_mm256_srai_epi32(d, 31), 0xf5));
    }
}

NSHUF_TARGET("avx2")
NSHUF_INLINE __m256i nshuf_zz_dec_avx2(int zz, size_t es, __m256i z, uint64_t c) {
    const __m256i zero = _mm256_setzero_si256();
    if (!zz)
        return z;
    switch (es) {
    case 1:
        z = _mm256_xor_si256(_mm256_and_si256(_mm256_srli_epi16(z, 1), _mm256_set1_epi8(0x7f)),
                             _mm256_sub_epi8(zero, _mm256_and_si256(z, _mm256_set1_epi8(1))));
        return _mm256_add_epi8(z, _mm256_set1_epi8((char)c));
    case 2:
        z = _mm256_xor_si256(_mm256_srli_epi16(z, 1), _mm256_srai_epi16(_mm256_slli_epi16(z, 15), 15));
        return _mm256_add_epi16(z, _mm256_set1_epi16((short)c));
    case 4:
        z = _mm256_xor_si256(_mm256_srli_epi32(z, 1), _mm256_srai_epi32(_mm256_slli_epi32(z, 31), 31));
        return _mm256_add_epi32(z, _mm256_set1_epi32((int)c));
    default:
        z = _mm256_xor_si256(_mm256_srli_epi64(z, 1),
                             _mm256_sub_epi64(zero, _mm256_and_si256(z, _mm256_set1_epi64x(1))));
        return _mm256_add_epi64(z, _mm256_set1_epi64x((long long)c));
    }
}

/* Store one 64-byte line from an aligned tile row. */
NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_store_line_avx2(uint8_t *dst, const void *src) {
    const __m256i *s = (const __m256i *)src;
    _mm256_storeu_si256((__m256i *)dst,        _mm256_load_si256(s));
    _mm256_storeu_si256((__m256i *)(dst + 32), _mm256_load_si256(s + 1));
}

/* Bit-transpose 512 input bytes into tile[b] = 64 bytes of plane b. */
NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_trans_bit_tile_avx2(uint32_t tile[8][16], const uint8_t *in,
                                            int zz, uint64_t center) {
    for (size_t k = 0; k < 16; k++) {
        __m256i u = nshuf_zz_enc_avx2(zz, 1, _mm256_loadu_si256((const __m256i *)(in + k * 32)), center);
        tile[7][k] = (uint32_t)_mm256_movemask_epi8(u);
        NSHUF_UNROLL(7)
        for (int b = 6; b >= 0; b--) {
            NSHUF_X86_OPT_BARRIER(u);
            u = _mm256_add_epi8(u, u);
            tile[b][k] = (uint32_t)_mm256_movemask_epi8(u);
        }
    }
}

NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_trans_bit_avx2_body(uint8_t *NSHUF_RESTRICT out,
                                            const uint8_t *NSHUF_RESTRICT in,
                                            size_t n, size_t plane_stride,
                                            int zz, uint64_t center) {
    const size_t p = n / 8;
    size_t i = 0;

    if (p >= 256 && NSHUF_PLANES_SHARE_SETS(plane_stride)) {
        /* Skewed stores (NSHUF_PLANES_SHARE_SETS) from a 4-line ring of tiles. */
        NSHUF_ALIGN64 uint32_t ring[4][8][16];
        const size_t lines = p / 64;
        for (size_t t = 0; t < lines + 3; t++) {
            if (t < lines)
                nshuf_trans_bit_tile_avx2(ring[t & 3], in + t * 512, zz, center);
            NSHUF_SKEW_FLUSH(t, lines, nshuf_store_line_avx2(out + b * plane_stride + l * 64, ring[l & 3][b]));
        }
        i = lines * 64;
    } else if (p >= 64) {
        NSHUF_ALIGN64 uint32_t tile[8][16];
        for (; i + 64 <= p; i += 64) {
            nshuf_trans_bit_tile_avx2(tile, in + i * 8, zz, center);
            NSHUF_UNROLL(8)
            for (size_t b = 0; b < 8; b++)
                nshuf_store_line_avx2(out + b * plane_stride + i, tile[b]);
        }
    }
    for (; i + 4 <= p; i += 4) {
        __m256i u = nshuf_zz_enc_avx2(zz, 1, _mm256_loadu_si256((const __m256i *)(in + i * 8)), center);
        nshuf_store32(out + 7 * plane_stride + i, (uint32_t)_mm256_movemask_epi8(u));
        NSHUF_UNROLL(7)
        for (int b = 6; b >= 0; b--) {
            NSHUF_X86_OPT_BARRIER(u);
            u = _mm256_add_epi8(u, u);
            nshuf_store32(out + (size_t)b * plane_stride + i, (uint32_t)_mm256_movemask_epi8(u));
        }
    }
    if (i < p)
        NSHUF_ZZ_CALL(nshuf_trans_bit_scalar, out + i, in + i * 8, (p - i) * 8, plane_stride, zz, center);
}
NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_trans_bit_avx2_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                             size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_bit_avx2_body, out, in, n, plane_stride, zz, center, 8, 8);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx2") static, nshuf_trans_bit_avx2)

NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_untrans_bit_avx2_impl(uint8_t *NSHUF_RESTRICT out,
                                              const uint8_t *NSHUF_RESTRICT in,
                                              size_t n, size_t plane_stride,
                                              int zz, uint64_t center) {
    const size_t p = n / 8;
    const __m256i perm = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);
    const __m256i m0 = _mm256_set1_epi64x(0x00aa00aa00aa00aaLL);
    const __m256i m1 = _mm256_set1_epi64x(0x0000cccc0000ccccLL);
    const __m256i m2 = _mm256_set1_epi64x(0x00000000f0f0f0f0LL);
    size_t i = 0;

    if (p >= 64) {
        NSHUF_ALIGN64 uint64_t tile[8][8];
        for (; i + 64 <= p; i += 64) {
            NSHUF_UNROLL(8)
            for (size_t b = 0; b < 8; b++) {
                __m256i lo = _mm256_loadu_si256((const __m256i *)(in + b * plane_stride + i));
                __m256i hi = _mm256_loadu_si256((const __m256i *)(in + b * plane_stride + i + 32));
                _mm256_store_si256((__m256i *)&tile[b][0], lo);
                _mm256_store_si256((__m256i *)&tile[b][4], hi);
            }
            for (size_t q = 0; q < 8; q++) {
                const __m128i a0 = _mm_loadl_epi64((const __m128i *)&tile[0][q]);
                const __m128i a1 = _mm_loadl_epi64((const __m128i *)&tile[1][q]);
                const __m128i a2 = _mm_loadl_epi64((const __m128i *)&tile[2][q]);
                const __m128i a3 = _mm_loadl_epi64((const __m128i *)&tile[3][q]);
                const __m128i a4 = _mm_loadl_epi64((const __m128i *)&tile[4][q]);
                const __m128i a5 = _mm_loadl_epi64((const __m128i *)&tile[5][q]);
                const __m128i a6 = _mm_loadl_epi64((const __m128i *)&tile[6][q]);
                const __m128i a7 = _mm_loadl_epi64((const __m128i *)&tile[7][q]);
                __m256i u0 = NSHUF_MM256_COMBINE(_mm_unpacklo_epi8(a0, a1), _mm_unpacklo_epi8(a4, a5));
                __m256i u1 = NSHUF_MM256_COMBINE(_mm_unpacklo_epi8(a2, a3), _mm_unpacklo_epi8(a6, a7));
                __m256i v0 = _mm256_unpacklo_epi16(u0, u1);
                __m256i v1 = _mm256_unpackhi_epi16(u0, u1);
                u0 = _mm256_permutevar8x32_epi32(v0, perm);
                u1 = _mm256_permutevar8x32_epi32(v1, perm);
                v0 = _mm256_and_si256(_mm256_xor_si256(u0, _mm256_srli_epi64(u0, 7)), m0);
                v1 = _mm256_and_si256(_mm256_xor_si256(u1, _mm256_srli_epi64(u1, 7)), m0);
                u0 = _mm256_xor_si256(_mm256_xor_si256(u0, _mm256_slli_epi64(v0, 7)), v0);
                u1 = _mm256_xor_si256(_mm256_xor_si256(u1, _mm256_slli_epi64(v1, 7)), v1);
                v0 = _mm256_and_si256(_mm256_xor_si256(u0, _mm256_srli_epi64(u0, 14)), m1);
                v1 = _mm256_and_si256(_mm256_xor_si256(u1, _mm256_srli_epi64(u1, 14)), m1);
                u0 = _mm256_xor_si256(_mm256_xor_si256(u0, _mm256_slli_epi64(v0, 14)), v0);
                u1 = _mm256_xor_si256(_mm256_xor_si256(u1, _mm256_slli_epi64(v1, 14)), v1);
                v0 = _mm256_and_si256(_mm256_xor_si256(u0, _mm256_srli_epi64(u0, 28)), m2);
                v1 = _mm256_and_si256(_mm256_xor_si256(u1, _mm256_srli_epi64(u1, 28)), m2);
                u0 = _mm256_xor_si256(_mm256_xor_si256(u0, _mm256_slli_epi64(v0, 28)), v0);
                u1 = _mm256_xor_si256(_mm256_xor_si256(u1, _mm256_slli_epi64(v1, 28)), v1);
                _mm256_storeu_si256((__m256i *)(out + (i + q * 8) * 8),      nshuf_zz_dec_avx2(zz, 1, u0, center));
                _mm256_storeu_si256((__m256i *)(out + (i + q * 8) * 8 + 32), nshuf_zz_dec_avx2(zz, 1, u1, center));
            }
        }
    }
    for (; i + 8 <= p; i += 8) {
        const __m128i a0 = _mm_loadl_epi64((const __m128i *)(in + 0 * plane_stride + i));
        const __m128i a1 = _mm_loadl_epi64((const __m128i *)(in + 1 * plane_stride + i));
        const __m128i a2 = _mm_loadl_epi64((const __m128i *)(in + 2 * plane_stride + i));
        const __m128i a3 = _mm_loadl_epi64((const __m128i *)(in + 3 * plane_stride + i));
        const __m128i a4 = _mm_loadl_epi64((const __m128i *)(in + 4 * plane_stride + i));
        const __m128i a5 = _mm_loadl_epi64((const __m128i *)(in + 5 * plane_stride + i));
        const __m128i a6 = _mm_loadl_epi64((const __m128i *)(in + 6 * plane_stride + i));
        const __m128i a7 = _mm_loadl_epi64((const __m128i *)(in + 7 * plane_stride + i));
        __m256i u0 = NSHUF_MM256_COMBINE(_mm_unpacklo_epi8(a0, a1), _mm_unpacklo_epi8(a4, a5));
        __m256i u1 = NSHUF_MM256_COMBINE(_mm_unpacklo_epi8(a2, a3), _mm_unpacklo_epi8(a6, a7));
        __m256i v0 = _mm256_unpacklo_epi16(u0, u1);
        __m256i v1 = _mm256_unpackhi_epi16(u0, u1);
        u0 = _mm256_permutevar8x32_epi32(v0, perm);
        u1 = _mm256_permutevar8x32_epi32(v1, perm);
        v0 = _mm256_and_si256(_mm256_xor_si256(u0, _mm256_srli_epi64(u0, 7)), m0);
        v1 = _mm256_and_si256(_mm256_xor_si256(u1, _mm256_srli_epi64(u1, 7)), m0);
        u0 = _mm256_xor_si256(_mm256_xor_si256(u0, _mm256_slli_epi64(v0, 7)), v0);
        u1 = _mm256_xor_si256(_mm256_xor_si256(u1, _mm256_slli_epi64(v1, 7)), v1);
        v0 = _mm256_and_si256(_mm256_xor_si256(u0, _mm256_srli_epi64(u0, 14)), m1);
        v1 = _mm256_and_si256(_mm256_xor_si256(u1, _mm256_srli_epi64(u1, 14)), m1);
        u0 = _mm256_xor_si256(_mm256_xor_si256(u0, _mm256_slli_epi64(v0, 14)), v0);
        u1 = _mm256_xor_si256(_mm256_xor_si256(u1, _mm256_slli_epi64(v1, 14)), v1);
        v0 = _mm256_and_si256(_mm256_xor_si256(u0, _mm256_srli_epi64(u0, 28)), m2);
        v1 = _mm256_and_si256(_mm256_xor_si256(u1, _mm256_srli_epi64(u1, 28)), m2);
        u0 = _mm256_xor_si256(_mm256_xor_si256(u0, _mm256_slli_epi64(v0, 28)), v0);
        u1 = _mm256_xor_si256(_mm256_xor_si256(u1, _mm256_slli_epi64(v1, 28)), v1);
        _mm256_storeu_si256((__m256i *)(out + i * 8),      nshuf_zz_dec_avx2(zz, 1, u0, center));
        _mm256_storeu_si256((__m256i *)(out + i * 8 + 32), nshuf_zz_dec_avx2(zz, 1, u1, center));
    }
    if (i < p)
        NSHUF_ZZ_CALL(nshuf_untrans_bit_scalar, out + i * 8, in + i, (p - i) * 8, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx2") static, nshuf_untrans_bit_avx2)

NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_trans_byte_2_avx2_body(uint8_t *NSHUF_RESTRICT out,
                                               const uint8_t *NSHUF_RESTRICT in,
                                               size_t n, size_t plane_stride,
                                               int zz, uint64_t center) {
    const __m256i mask = _mm256_set1_epi16(0x00ff);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i a0 = nshuf_zz_enc_avx2(zz, 2, _mm256_loadu_si256((const __m256i *)(in + i * 2)), center);
        const __m256i a1 = nshuf_zz_enc_avx2(zz, 2, _mm256_loadu_si256((const __m256i *)(in + i * 2 + 32)), center);
        const __m256i u0 = _mm256_permute2x128_si256(a0, a1, 0x20);
        const __m256i u1 = _mm256_permute2x128_si256(a0, a1, 0x31);
        _mm256_storeu_si256((__m256i *)(out + 0 * plane_stride + i),
                            _mm256_packus_epi16(_mm256_and_si256(u0, mask), _mm256_and_si256(u1, mask)));
        _mm256_storeu_si256((__m256i *)(out + 1 * plane_stride + i),
                            _mm256_packus_epi16(_mm256_srli_epi16(u0, 8),   _mm256_srli_epi16(u1, 8)));
    }
    if (i < n)
        NSHUF_CALL_SSE2(trans_byte_2, out + i, in + i * 2, n - i, plane_stride, zz, center);
}
NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_trans_byte_2_avx2_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                                size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_byte_2_avx2_body, out, in, n, plane_stride, zz, center, 1, 2);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx2") static, nshuf_trans_byte_2_avx2)

NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_untrans_byte_2_avx2_impl(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride,
                                                 int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i u0 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i *)(in + 0 * plane_stride + i)), 0xd8);
        const __m256i u1 = _mm256_permute4x64_epi64(_mm256_loadu_si256((const __m256i *)(in + 1 * plane_stride + i)), 0xd8);
        _mm256_storeu_si256((__m256i *)(out + i * 2),      nshuf_zz_dec_avx2(zz, 2, _mm256_unpacklo_epi8(u0, u1), center));
        _mm256_storeu_si256((__m256i *)(out + i * 2 + 32), nshuf_zz_dec_avx2(zz, 2, _mm256_unpackhi_epi8(u0, u1), center));
    }
    if (i < n)
        NSHUF_CALL_SSE2(untrans_byte_2, out + i * 2, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx2") static, nshuf_untrans_byte_2_avx2)

/* 32 elements (128B) per iteration with 4 full 256-bit stores. */
NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_trans_byte_4_avx2_body(uint8_t *NSHUF_RESTRICT out,
                                               const uint8_t *NSHUF_RESTRICT in,
                                               size_t n, size_t plane_stride,
                                               int zz, uint64_t center) {
    const __m256i shuf = _mm256_set_epi64x(0x0f0b07030e0a0602LL, 0x0d0905010c080400LL,
                                           0x0f0b07030e0a0602LL, 0x0d0905010c080400LL);
    const __m256i perm = _mm256_set_epi32(7, 3, 6, 2, 5, 1, 4, 0);
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i s0 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 4, _mm256_loadu_si256((const __m256i *)(in + i * 4 + 0)), center),  shuf);
        const __m256i s1 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 4, _mm256_loadu_si256((const __m256i *)(in + i * 4 + 32)), center), shuf);
        const __m256i s2 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 4, _mm256_loadu_si256((const __m256i *)(in + i * 4 + 64)), center), shuf);
        const __m256i s3 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 4, _mm256_loadu_si256((const __m256i *)(in + i * 4 + 96)), center), shuf);
        const __m256i u0 = _mm256_unpacklo_epi32(s0, s1), u1 = _mm256_unpackhi_epi32(s0, s1);
        const __m256i u2 = _mm256_unpacklo_epi32(s2, s3), u3 = _mm256_unpackhi_epi32(s2, s3);
        _mm256_storeu_si256((__m256i *)(out + 0 * plane_stride + i),
                            _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(u0, u2), perm));
        _mm256_storeu_si256((__m256i *)(out + 1 * plane_stride + i),
                            _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(u0, u2), perm));
        _mm256_storeu_si256((__m256i *)(out + 2 * plane_stride + i),
                            _mm256_permutevar8x32_epi32(_mm256_unpacklo_epi64(u1, u3), perm));
        _mm256_storeu_si256((__m256i *)(out + 3 * plane_stride + i),
                            _mm256_permutevar8x32_epi32(_mm256_unpackhi_epi64(u1, u3), perm));
    }
    if (i < n)
        NSHUF_CALL_SSE2(trans_byte_4, out + i, in + i * 4, n - i, plane_stride, zz, center);
}
NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_trans_byte_4_avx2_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                                size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_byte_4_avx2_body, out, in, n, plane_stride, zz, center, 1, 4);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx2") static, nshuf_trans_byte_4_avx2)

NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_untrans_byte_4_avx2_impl(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride,
                                                 int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i a0 = _mm256_loadu_si256((const __m256i *)(in + 0 * plane_stride + i));
        const __m256i a1 = _mm256_loadu_si256((const __m256i *)(in + 1 * plane_stride + i));
        const __m256i a2 = _mm256_loadu_si256((const __m256i *)(in + 2 * plane_stride + i));
        const __m256i a3 = _mm256_loadu_si256((const __m256i *)(in + 3 * plane_stride + i));
        const __m256i u0 = _mm256_unpacklo_epi8(a0, a1), u1 = _mm256_unpackhi_epi8(a0, a1);
        const __m256i u2 = _mm256_unpacklo_epi8(a2, a3), u3 = _mm256_unpackhi_epi8(a2, a3);
        const __m256i v0 = _mm256_unpacklo_epi16(u0, u2), v1 = _mm256_unpackhi_epi16(u0, u2);
        const __m256i v2 = _mm256_unpacklo_epi16(u1, u3), v3 = _mm256_unpackhi_epi16(u1, u3);
        _mm256_storeu_si256((__m256i *)(out + i * 4 + 0),  nshuf_zz_dec_avx2(zz, 4, _mm256_permute2x128_si256(v0, v1, 0x20), center));
        _mm256_storeu_si256((__m256i *)(out + i * 4 + 32), nshuf_zz_dec_avx2(zz, 4, _mm256_permute2x128_si256(v2, v3, 0x20), center));
        _mm256_storeu_si256((__m256i *)(out + i * 4 + 64), nshuf_zz_dec_avx2(zz, 4, _mm256_permute2x128_si256(v0, v1, 0x31), center));
        _mm256_storeu_si256((__m256i *)(out + i * 4 + 96), nshuf_zz_dec_avx2(zz, 4, _mm256_permute2x128_si256(v2, v3, 0x31), center));
    }
    if (i < n)
        NSHUF_CALL_SSE2(untrans_byte_4, out + i * 4, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx2") static, nshuf_untrans_byte_4_avx2)

/* 32 elements (256B) transposed into p[0..7], p[b] = 32 bytes of plane b. */
NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_trans_byte_8_32_avx2(__m256i p[8], const uint8_t *in,
                                             int zz, uint64_t center) {
    const __m256i shuf8 = _mm256_set_epi64x(0x0f070e060d050c04LL, 0x0b030a0209010800LL,
                                            0x0f070e060d050c04LL, 0x0b030a0209010800LL);
    const __m256i shuf_fix = _mm256_set_epi64x(0x0f0e07060d0c0504LL, 0x0b0a030209080100LL,
                                               0x0f0e07060d0c0504LL, 0x0b0a030209080100LL);
    const __m256i s0 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 8, _mm256_loadu_si256((const __m256i *)(in + 32 * 0)), center), shuf8);
    const __m256i s1 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 8, _mm256_loadu_si256((const __m256i *)(in + 32 * 1)), center), shuf8);
    const __m256i s2 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 8, _mm256_loadu_si256((const __m256i *)(in + 32 * 2)), center), shuf8);
    const __m256i s3 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 8, _mm256_loadu_si256((const __m256i *)(in + 32 * 3)), center), shuf8);
    const __m256i s4 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 8, _mm256_loadu_si256((const __m256i *)(in + 32 * 4)), center), shuf8);
    const __m256i s5 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 8, _mm256_loadu_si256((const __m256i *)(in + 32 * 5)), center), shuf8);
    const __m256i s6 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 8, _mm256_loadu_si256((const __m256i *)(in + 32 * 6)), center), shuf8);
    const __m256i s7 = _mm256_shuffle_epi8(nshuf_zz_enc_avx2(zz, 8, _mm256_loadu_si256((const __m256i *)(in + 32 * 7)), center), shuf8);
    const __m256i u0 = _mm256_unpacklo_epi16(s0, s1), u1 = _mm256_unpackhi_epi16(s0, s1);
    const __m256i u2 = _mm256_unpacklo_epi16(s2, s3), u3 = _mm256_unpackhi_epi16(s2, s3);
    const __m256i u4 = _mm256_unpacklo_epi16(s4, s5), u5 = _mm256_unpackhi_epi16(s4, s5);
    const __m256i u6 = _mm256_unpacklo_epi16(s6, s7), u7 = _mm256_unpackhi_epi16(s6, s7);
    const __m256i w0 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(_mm256_unpacklo_epi32(u0, u2), 0xd8), shuf_fix);
    const __m256i w1 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(_mm256_unpackhi_epi32(u0, u2), 0xd8), shuf_fix);
    const __m256i w2 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(_mm256_unpacklo_epi32(u1, u3), 0xd8), shuf_fix);
    const __m256i w3 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(_mm256_unpackhi_epi32(u1, u3), 0xd8), shuf_fix);
    const __m256i w4 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(_mm256_unpacklo_epi32(u4, u6), 0xd8), shuf_fix);
    const __m256i w5 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(_mm256_unpackhi_epi32(u4, u6), 0xd8), shuf_fix);
    const __m256i w6 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(_mm256_unpacklo_epi32(u5, u7), 0xd8), shuf_fix);
    const __m256i w7 = _mm256_shuffle_epi8(_mm256_permute4x64_epi64(_mm256_unpackhi_epi32(u5, u7), 0xd8), shuf_fix);
    p[0] = _mm256_permute2x128_si256(w0, w4, 0x20);
    p[1] = _mm256_permute2x128_si256(w0, w4, 0x31);
    p[2] = _mm256_permute2x128_si256(w1, w5, 0x20);
    p[3] = _mm256_permute2x128_si256(w1, w5, 0x31);
    p[4] = _mm256_permute2x128_si256(w2, w6, 0x20);
    p[5] = _mm256_permute2x128_si256(w2, w6, 0x31);
    p[6] = _mm256_permute2x128_si256(w3, w7, 0x20);
    p[7] = _mm256_permute2x128_si256(w3, w7, 0x31);
}

/* 64 elements (512B) into tile[b] = 64 bytes of plane b. */
NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_trans_byte_8_tile_avx2(uint8_t tile[8][64], const uint8_t *in,
                                               int zz, uint64_t center) {
    NSHUF_UNROLL(2)
    for (size_t half = 0; half < 2; half++) {
        __m256i p[8];
        nshuf_trans_byte_8_32_avx2(p, in + half * 256, zz, center);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            _mm256_store_si256((__m256i *)(tile[b] + half * 32), p[b]);
    }
}

/* 32 elements (256B) per iteration in AVX2; skewed 4-line ring near 4 KiB plane_stride. */
NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_trans_byte_8_avx2_body(uint8_t *NSHUF_RESTRICT out,
                                               const uint8_t *NSHUF_RESTRICT in,
                                               size_t n, size_t plane_stride,
                                               int zz, uint64_t center) {
    size_t i = 0;
    if (n >= 256 && NSHUF_PLANES_SHARE_SETS(plane_stride)) {
        NSHUF_ALIGN64 uint8_t ring[4][8][64];
        const size_t lines = n / 64;
        for (size_t t = 0; t < lines + 3; t++) {
            if (t < lines)
                nshuf_trans_byte_8_tile_avx2(ring[t & 3], in + t * 512, zz, center);
            NSHUF_SKEW_FLUSH(t, lines, nshuf_store_line_avx2(out + b * plane_stride + l * 64, ring[l & 3][b]));
        }
        i = lines * 64;
    }
    for (; i + 32 <= n; i += 32) {
        __m256i p[8];
        nshuf_trans_byte_8_32_avx2(p, in + i * 8, zz, center);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            _mm256_storeu_si256((__m256i *)(out + b * plane_stride + i), p[b]);
    }
    if (i < n)
        NSHUF_CALL_SSE2(trans_byte_8, out + i, in + i * 8, n - i, plane_stride, zz, center);
}
NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_trans_byte_8_avx2_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                                size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_byte_8_avx2_body, out, in, n, plane_stride, zz, center, 1, 8);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx2") static, nshuf_trans_byte_8_avx2)

NSHUF_TARGET("avx2")
NSHUF_INLINE void nshuf_untrans_byte_8_avx2_impl(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride,
                                                 int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const __m256i a0 = _mm256_loadu_si256((const __m256i *)(in + 0 * plane_stride + i));
        const __m256i a1 = _mm256_loadu_si256((const __m256i *)(in + 1 * plane_stride + i));
        const __m256i a2 = _mm256_loadu_si256((const __m256i *)(in + 2 * plane_stride + i));
        const __m256i a3 = _mm256_loadu_si256((const __m256i *)(in + 3 * plane_stride + i));
        const __m256i a4 = _mm256_loadu_si256((const __m256i *)(in + 4 * plane_stride + i));
        const __m256i a5 = _mm256_loadu_si256((const __m256i *)(in + 5 * plane_stride + i));
        const __m256i a6 = _mm256_loadu_si256((const __m256i *)(in + 6 * plane_stride + i));
        const __m256i a7 = _mm256_loadu_si256((const __m256i *)(in + 7 * plane_stride + i));
        const __m256i u0 = _mm256_unpacklo_epi8(a0, a1), u1 = _mm256_unpackhi_epi8(a0, a1);
        const __m256i u2 = _mm256_unpacklo_epi8(a2, a3), u3 = _mm256_unpackhi_epi8(a2, a3);
        const __m256i u4 = _mm256_unpacklo_epi8(a4, a5), u5 = _mm256_unpackhi_epi8(a4, a5);
        const __m256i u6 = _mm256_unpacklo_epi8(a6, a7), u7 = _mm256_unpackhi_epi8(a6, a7);
        const __m256i v0 = _mm256_unpacklo_epi16(u0, u2), v1 = _mm256_unpackhi_epi16(u0, u2);
        const __m256i v2 = _mm256_unpacklo_epi16(u1, u3), v3 = _mm256_unpackhi_epi16(u1, u3);
        const __m256i v4 = _mm256_unpacklo_epi16(u4, u6), v5 = _mm256_unpackhi_epi16(u4, u6);
        const __m256i v6 = _mm256_unpacklo_epi16(u5, u7), v7 = _mm256_unpackhi_epi16(u5, u7);
        const __m256i w0 = _mm256_unpacklo_epi32(v0, v4), w1 = _mm256_unpackhi_epi32(v0, v4);
        const __m256i w2 = _mm256_unpacklo_epi32(v1, v5), w3 = _mm256_unpackhi_epi32(v1, v5);
        const __m256i w4 = _mm256_unpacklo_epi32(v2, v6), w5 = _mm256_unpackhi_epi32(v2, v6);
        const __m256i w6 = _mm256_unpacklo_epi32(v3, v7), w7 = _mm256_unpackhi_epi32(v3, v7);
        _mm256_storeu_si256((__m256i *)(out + i * 8 + 32 * 0), nshuf_zz_dec_avx2(zz, 8, _mm256_permute2x128_si256(w0, w1, 0x20), center));
        _mm256_storeu_si256((__m256i *)(out + i * 8 + 32 * 1), nshuf_zz_dec_avx2(zz, 8, _mm256_permute2x128_si256(w2, w3, 0x20), center));
        _mm256_storeu_si256((__m256i *)(out + i * 8 + 32 * 2), nshuf_zz_dec_avx2(zz, 8, _mm256_permute2x128_si256(w4, w5, 0x20), center));
        _mm256_storeu_si256((__m256i *)(out + i * 8 + 32 * 3), nshuf_zz_dec_avx2(zz, 8, _mm256_permute2x128_si256(w6, w7, 0x20), center));
        _mm256_storeu_si256((__m256i *)(out + i * 8 + 32 * 4), nshuf_zz_dec_avx2(zz, 8, _mm256_permute2x128_si256(w0, w1, 0x31), center));
        _mm256_storeu_si256((__m256i *)(out + i * 8 + 32 * 5), nshuf_zz_dec_avx2(zz, 8, _mm256_permute2x128_si256(w2, w3, 0x31), center));
        _mm256_storeu_si256((__m256i *)(out + i * 8 + 32 * 6), nshuf_zz_dec_avx2(zz, 8, _mm256_permute2x128_si256(w4, w5, 0x31), center));
        _mm256_storeu_si256((__m256i *)(out + i * 8 + 32 * 7), nshuf_zz_dec_avx2(zz, 8, _mm256_permute2x128_si256(w6, w7, 0x31), center));
    }
    if (i < n)
        NSHUF_CALL_SSE2(untrans_byte_8, out + i * 8, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx2") static, nshuf_untrans_byte_8_avx2)

NSHUF_OPS_DECL neoshuf_ops_avx2 = {
    "avx2",
    0,
    nshuf_trans_bit_avx2,
    nshuf_untrans_bit_avx2,
    nshuf_trans_byte_2_avx2,
    nshuf_untrans_byte_2_avx2,
    nshuf_trans_byte_4_avx2,
    nshuf_untrans_byte_4_avx2,
    nshuf_trans_byte_8_avx2,
    nshuf_untrans_byte_8_avx2,
    nshuf_trans_bit_avx2_zz,
    nshuf_untrans_bit_avx2_zz,
    nshuf_trans_byte_2_avx2_zz,
    nshuf_untrans_byte_2_avx2_zz,
    nshuf_trans_byte_4_avx2_zz,
    nshuf_untrans_byte_4_avx2_zz,
    nshuf_trans_byte_8_avx2_zz,
    nshuf_untrans_byte_8_avx2_zz
};
#endif /* NEOSHUF_EMIT_AVX2 */

/* =========================================================================
 * AVX2 + GFNI kernels (for Intel hybrid/laptop/desktop CPUs without AVX-512)
 * ========================================================================= */
#if NEOSHUF_EMIT_AVX2_GFNI

NSHUF_TARGET("avx2,gfni")
NSHUF_INLINE void nshuf_trans_bit_avx2_gfni_body(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride,
                                                 int zz, uint64_t center) {
    const size_t p = n / 8;
    const __m256i bswap64 = _mm256_set_epi64x(0x08090a0b0c0d0e0fLL, 0x0001020304050607LL,
                                              0x08090a0b0c0d0e0fLL, 0x0001020304050607LL);
    const __m256i i8 = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    /* Within each 128-bit lane, put byte k of both qwords side by side: after the
       affine, those are the two bytes of one plane from that lane's 16 input bytes. */
    const __m256i shuf2 = _mm256_set_epi64x(0x0f070e060d050c04LL, 0x0b030a0209010800LL,
                                            0x0f070e060d050c04LL, 0x0b030a0209010800LL);
    size_t i = 0;

    if (p >= 64) {
        NSHUF_ALIGN64 uint8_t tile[8][64];
        for (; i + 64 <= p; i += 64) {
            NSHUF_UNROLL(2)
            for (size_t half = 0; half < 2; half++) {
                const uint8_t *src = in + (i + half * 32) * 8;
                __m256i s[8];
                NSHUF_UNROLL(8)
                for (size_t k = 0; k < 8; k++) {
                    const __m256i a = nshuf_zz_enc_avx2(zz, 1, _mm256_loadu_si256((const __m256i *)(src + k * 32)), center);
                    const __m256i u = _mm256_gf2p8affine_epi64_epi8(i8, _mm256_shuffle_epi8(a, bswap64), 0);
                    s[k] = _mm256_shuffle_epi8(u, shuf2);
                }
                const __m256i u0 = _mm256_unpacklo_epi16(s[0], s[1]), u1 = _mm256_unpackhi_epi16(s[0], s[1]);
                const __m256i u2 = _mm256_unpacklo_epi16(s[2], s[3]), u3 = _mm256_unpackhi_epi16(s[2], s[3]);
                const __m256i u4 = _mm256_unpacklo_epi16(s[4], s[5]), u5 = _mm256_unpackhi_epi16(s[4], s[5]);
                const __m256i u6 = _mm256_unpacklo_epi16(s[6], s[7]), u7 = _mm256_unpackhi_epi16(s[6], s[7]);
                const __m256i w0 = _mm256_unpacklo_epi32(u0, u2), w1 = _mm256_unpackhi_epi32(u0, u2);
                const __m256i w2 = _mm256_unpacklo_epi32(u1, u3), w3 = _mm256_unpackhi_epi32(u1, u3);
                const __m256i w4 = _mm256_unpacklo_epi32(u4, u6), w5 = _mm256_unpackhi_epi32(u4, u6);
                const __m256i w6 = _mm256_unpacklo_epi32(u5, u7), w7 = _mm256_unpackhi_epi32(u5, u7);
                const __m256i z0 = _mm256_unpacklo_epi64(w0, w4), z1 = _mm256_unpackhi_epi64(w0, w4);
                const __m256i z2 = _mm256_unpacklo_epi64(w1, w5), z3 = _mm256_unpackhi_epi64(w1, w5);
                const __m256i z4 = _mm256_unpacklo_epi64(w2, w6), z5 = _mm256_unpackhi_epi64(w2, w6);
                const __m256i z6 = _mm256_unpacklo_epi64(w3, w7), z7 = _mm256_unpackhi_epi64(w3, w7);
                /* z[b] holds plane b's 32 output bytes as byte pairs, in qwords
                   q0 = bytes 0,1,4,5,8,9,12,13; q1 = 16,17,20,21,...,29;
                   q2 = 2,3,6,7,...,15; q3 = 18,19,22,23,...,31.  permute4x64(0xd8)
                   puts q0,q2 in the low lane and q1,q3 in the high one; `fix` then
                   interleaves the pairs within each lane into bytes 0..15 / 16..31. */
                const __m256i p0 = _mm256_permute4x64_epi64(z0, 0xd8);
                const __m256i p1 = _mm256_permute4x64_epi64(z1, 0xd8);
                const __m256i p2 = _mm256_permute4x64_epi64(z2, 0xd8);
                const __m256i p3 = _mm256_permute4x64_epi64(z3, 0xd8);
                const __m256i p4 = _mm256_permute4x64_epi64(z4, 0xd8);
                const __m256i p5 = _mm256_permute4x64_epi64(z5, 0xd8);
                const __m256i p6 = _mm256_permute4x64_epi64(z6, 0xd8);
                const __m256i p7 = _mm256_permute4x64_epi64(z7, 0xd8);
                const __m256i fix = _mm256_set_epi64x(0x0f0e07060d0c0504LL, 0x0b0a030209080100LL,
                                                      0x0f0e07060d0c0504LL, 0x0b0a030209080100LL);
                size_t off = half * 32;
                _mm256_store_si256((__m256i *)&tile[0][off], _mm256_shuffle_epi8(p0, fix));
                _mm256_store_si256((__m256i *)&tile[1][off], _mm256_shuffle_epi8(p1, fix));
                _mm256_store_si256((__m256i *)&tile[2][off], _mm256_shuffle_epi8(p2, fix));
                _mm256_store_si256((__m256i *)&tile[3][off], _mm256_shuffle_epi8(p3, fix));
                _mm256_store_si256((__m256i *)&tile[4][off], _mm256_shuffle_epi8(p4, fix));
                _mm256_store_si256((__m256i *)&tile[5][off], _mm256_shuffle_epi8(p5, fix));
                _mm256_store_si256((__m256i *)&tile[6][off], _mm256_shuffle_epi8(p6, fix));
                _mm256_store_si256((__m256i *)&tile[7][off], _mm256_shuffle_epi8(p7, fix));
            }
            NSHUF_UNROLL(8)
            for (size_t b = 0; b < 8; b++) {
                _mm256_storeu_si256((__m256i *)(out + b * plane_stride + i),
                                    _mm256_load_si256((const __m256i *)&tile[b][0]));
                _mm256_storeu_si256((__m256i *)(out + b * plane_stride + i + 32),
                                    _mm256_load_si256((const __m256i *)&tile[b][32]));
            }
        }
    }
    if (i < p)
        NSHUF_ZZ_CALL(nshuf_trans_bit_avx2, out + i, in + i * 8, (p - i) * 8, plane_stride, zz, center);
}
NSHUF_TARGET("avx2,gfni")
NSHUF_INLINE void nshuf_trans_bit_avx2_gfni_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                                  size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_bit_avx2_gfni_body, out, in, n, plane_stride, zz, center, 8, 8);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx2,gfni") static, nshuf_trans_bit_avx2_gfni)

NSHUF_TARGET("avx2,gfni")
NSHUF_INLINE void nshuf_untrans_bit_avx2_gfni_impl(uint8_t *NSHUF_RESTRICT out,
                                                   const uint8_t *NSHUF_RESTRICT in,
                                                   size_t n, size_t plane_stride,
                                                   int zz, uint64_t center) {
    const size_t p = n / 8;
    const __m256i i8 = _mm256_set1_epi64x((long long)0x8040201008040201ULL);
    size_t i = 0;

    if (p >= 64) {
        NSHUF_ALIGN64 uint8_t tile[8][64];
        for (; i + 64 <= p; i += 64) {
            /* Load reversed planes into tile[0..7] or directly reverse order in register:
               using p[7..0] eliminates bswap64 before gf2p8affineqb! */
            NSHUF_UNROLL(8)
            for (size_t b = 0; b < 8; b++) {
                _mm256_store_si256((__m256i *)&tile[7 - b][0],
                                   _mm256_loadu_si256((const __m256i *)(in + b * plane_stride + i)));
                _mm256_store_si256((__m256i *)&tile[7 - b][32],
                                   _mm256_loadu_si256((const __m256i *)(in + b * plane_stride + i + 32)));
            }
            NSHUF_UNROLL(2)
            for (size_t half = 0; half < 2; half++) {
                const size_t off = half * 32;
                const __m256i a0 = _mm256_load_si256((const __m256i *)&tile[0][off]);
                const __m256i a1 = _mm256_load_si256((const __m256i *)&tile[1][off]);
                const __m256i a2 = _mm256_load_si256((const __m256i *)&tile[2][off]);
                const __m256i a3 = _mm256_load_si256((const __m256i *)&tile[3][off]);
                const __m256i a4 = _mm256_load_si256((const __m256i *)&tile[4][off]);
                const __m256i a5 = _mm256_load_si256((const __m256i *)&tile[5][off]);
                const __m256i a6 = _mm256_load_si256((const __m256i *)&tile[6][off]);
                const __m256i a7 = _mm256_load_si256((const __m256i *)&tile[7][off]);
                const __m256i u0 = _mm256_unpacklo_epi8(a0, a1), u1 = _mm256_unpackhi_epi8(a0, a1);
                const __m256i u2 = _mm256_unpacklo_epi8(a2, a3), u3 = _mm256_unpackhi_epi8(a2, a3);
                const __m256i u4 = _mm256_unpacklo_epi8(a4, a5), u5 = _mm256_unpackhi_epi8(a4, a5);
                const __m256i u6 = _mm256_unpacklo_epi8(a6, a7), u7 = _mm256_unpackhi_epi8(a6, a7);
                const __m256i v0 = _mm256_unpacklo_epi16(u0, u2), v1 = _mm256_unpackhi_epi16(u0, u2);
                const __m256i v2 = _mm256_unpacklo_epi16(u1, u3), v3 = _mm256_unpackhi_epi16(u1, u3);
                const __m256i v4 = _mm256_unpacklo_epi16(u4, u6), v5 = _mm256_unpackhi_epi16(u4, u6);
                const __m256i v6 = _mm256_unpacklo_epi16(u5, u7), v7 = _mm256_unpackhi_epi16(u5, u7);
                const __m256i w0 = _mm256_gf2p8affine_epi64_epi8(i8, _mm256_unpacklo_epi32(v0, v4), 0);
                const __m256i w1 = _mm256_gf2p8affine_epi64_epi8(i8, _mm256_unpackhi_epi32(v0, v4), 0);
                const __m256i w2 = _mm256_gf2p8affine_epi64_epi8(i8, _mm256_unpacklo_epi32(v1, v5), 0);
                const __m256i w3 = _mm256_gf2p8affine_epi64_epi8(i8, _mm256_unpackhi_epi32(v1, v5), 0);
                const __m256i w4 = _mm256_gf2p8affine_epi64_epi8(i8, _mm256_unpacklo_epi32(v2, v6), 0);
                const __m256i w5 = _mm256_gf2p8affine_epi64_epi8(i8, _mm256_unpackhi_epi32(v2, v6), 0);
                const __m256i w6 = _mm256_gf2p8affine_epi64_epi8(i8, _mm256_unpacklo_epi32(v3, v7), 0);
                const __m256i w7 = _mm256_gf2p8affine_epi64_epi8(i8, _mm256_unpackhi_epi32(v3, v7), 0);
                uint8_t *dst = out + (i + off) * 8;
                _mm256_storeu_si256((__m256i *)(dst + 32 * 0), nshuf_zz_dec_avx2(zz, 1, _mm256_permute2x128_si256(w0, w1, 0x20), center));
                _mm256_storeu_si256((__m256i *)(dst + 32 * 1), nshuf_zz_dec_avx2(zz, 1, _mm256_permute2x128_si256(w2, w3, 0x20), center));
                _mm256_storeu_si256((__m256i *)(dst + 32 * 2), nshuf_zz_dec_avx2(zz, 1, _mm256_permute2x128_si256(w4, w5, 0x20), center));
                _mm256_storeu_si256((__m256i *)(dst + 32 * 3), nshuf_zz_dec_avx2(zz, 1, _mm256_permute2x128_si256(w6, w7, 0x20), center));
                _mm256_storeu_si256((__m256i *)(dst + 32 * 4), nshuf_zz_dec_avx2(zz, 1, _mm256_permute2x128_si256(w0, w1, 0x31), center));
                _mm256_storeu_si256((__m256i *)(dst + 32 * 5), nshuf_zz_dec_avx2(zz, 1, _mm256_permute2x128_si256(w2, w3, 0x31), center));
                _mm256_storeu_si256((__m256i *)(dst + 32 * 6), nshuf_zz_dec_avx2(zz, 1, _mm256_permute2x128_si256(w4, w5, 0x31), center));
                _mm256_storeu_si256((__m256i *)(dst + 32 * 7), nshuf_zz_dec_avx2(zz, 1, _mm256_permute2x128_si256(w6, w7, 0x31), center));
            }
        }
    }
    if (i < p)
        NSHUF_ZZ_CALL(nshuf_untrans_bit_avx2, out + i * 8, in + i, (p - i) * 8, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx2,gfni") static, nshuf_untrans_bit_avx2_gfni)

NSHUF_OPS_DECL neoshuf_ops_avx2_gfni = {
    "avx2_gfni",
    0,
    nshuf_trans_bit_avx2_gfni,
    nshuf_untrans_bit_avx2_gfni,
    nshuf_trans_byte_2_avx2,
    nshuf_untrans_byte_2_avx2,
    nshuf_trans_byte_4_avx2,
    nshuf_untrans_byte_4_avx2,
    nshuf_trans_byte_8_avx2,
    nshuf_untrans_byte_8_avx2,
    nshuf_trans_bit_avx2_gfni_zz,
    nshuf_untrans_bit_avx2_gfni_zz,
    nshuf_trans_byte_2_avx2_zz,
    nshuf_untrans_byte_2_avx2_zz,
    nshuf_trans_byte_4_avx2_zz,
    nshuf_untrans_byte_4_avx2_zz,
    nshuf_trans_byte_8_avx2_zz,
    nshuf_untrans_byte_8_avx2_zz
};
#endif /* NEOSHUF_EMIT_AVX2_GFNI */

/* =========================================================================
 * AVX-512 centre + zigzag helpers (shared by the AVX-512BW and VBMI tiers)
 * ========================================================================= */
#if NEOSHUF_EMIT_AVX512BW || NEOSHUF_EMIT_AVX512VBMI_GFNI

/*
 * Centre + zigzag on lanes of `es` bytes (1, 2, 4, 8): nshuf_zz_enc_* after a
 * load, nshuf_zz_dec_* before a store (see nshuf_zz_enc / nshuf_zz_dec).
 * Identity when zz == 0; zz and es are constants at every call site.
 */
NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE __m512i nshuf_zz_enc_avx512(int zz, size_t es, __m512i x, uint64_t c) {
    __m512i d;
    if (!zz)
        return x;
    switch (es) {
    case 1:
        d = _mm512_sub_epi8(x, _mm512_set1_epi8((char)c));
        return _mm512_xor_si512(_mm512_add_epi8(d, d), _mm512_movm_epi8(_mm512_movepi8_mask(d)));
    case 2:
        d = _mm512_sub_epi16(x, _mm512_set1_epi16((short)c));
        return _mm512_xor_si512(_mm512_add_epi16(d, d), _mm512_srai_epi16(d, 15));
    case 4:
        d = _mm512_sub_epi32(x, _mm512_set1_epi32((int)c));
        return _mm512_xor_si512(_mm512_add_epi32(d, d), _mm512_srai_epi32(d, 31));
    default:
        d = _mm512_sub_epi64(x, _mm512_set1_epi64((long long)c));
        return _mm512_xor_si512(_mm512_add_epi64(d, d), _mm512_srai_epi64(d, 63));
    }
}

NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE __m512i nshuf_zz_dec_avx512(int zz, size_t es, __m512i z, uint64_t c) {
    if (!zz)
        return z;
    switch (es) {
    case 1:
        z = _mm512_xor_si512(_mm512_and_si512(_mm512_srli_epi16(z, 1), _mm512_set1_epi8(0x7f)),
                             _mm512_sub_epi8(_mm512_setzero_si512(), _mm512_and_si512(z, _mm512_set1_epi8(1))));
        return _mm512_add_epi8(z, _mm512_set1_epi8((char)c));
    case 2:
        z = _mm512_xor_si512(_mm512_srli_epi16(z, 1), _mm512_srai_epi16(_mm512_slli_epi16(z, 15), 15));
        return _mm512_add_epi16(z, _mm512_set1_epi16((short)c));
    case 4:
        z = _mm512_xor_si512(_mm512_srli_epi32(z, 1), _mm512_srai_epi32(_mm512_slli_epi32(z, 31), 31));
        return _mm512_add_epi32(z, _mm512_set1_epi32((int)c));
    default:
        z = _mm512_xor_si512(_mm512_srli_epi64(z, 1), _mm512_srai_epi64(_mm512_slli_epi64(z, 63), 63));
        return _mm512_add_epi64(z, _mm512_set1_epi64((long long)c));
    }
}

#endif /* NEOSHUF_EMIT_AVX512BW || NEOSHUF_EMIT_AVX512VBMI_GFNI */

/* =========================================================================
 * AVX-512BW kernels (8x8 qword cache-line tiling + 512-bit 2/4B byte xpose)
 * ========================================================================= */
#if NEOSHUF_EMIT_AVX512BW

NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE uint64_t nshuf_mm_cvtsi128_u64(__m128i a) {
#if defined(__x86_64__) || defined(_M_X64)
    return (uint64_t)_mm_cvtsi128_si64(a);
#else
    uint64_t r;
    _mm_storel_epi64((__m128i *)&r, a);
    return r;
#endif
}

/*
 * Delta swap between two registers of an 8x8 bit transpose: the bits of a and b
 * selected by m go to a (b's moved up by s), the others to b (a's moved down).
 */
#define NSHUF_BITSWAP_AVX512(a, b, s, m)                                       \
    do {                                                                       \
        const __m512i a_ = (a);                                                \
        (a) = _mm512_ternarylogic_epi64((m), a_, _mm512_slli_epi64((b), (s)), 0xca); \
        (b) = _mm512_ternarylogic_epi64((m), _mm512_srli_epi64(a_, (s)), (b), 0xca); \
    } while (0)

/*
 * Bit-transpose 512 input bytes: z[b] = 64 bytes of plane b.
 *
 * All in vector registers.  Going through mask registers (vptestmb + kmovq)
 * was 1.7-3 times slower on Cascade Lake with GCC and 1.3-1.6 times with Clang.
 * GCC also stored each line as 8 qwords and loaded it back as one zmm, probably
 * without store forwarding.
 */
NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE void nshuf_trans_bit_line_avx512bw(__m512i z[8], const uint8_t *in,
                                                int zz, uint64_t center) {
    /* Per 128-bit lane: word m = bytes m and m + 8. */
    const __m512i pairs = _mm512_set4_epi32(0x0f070e06, 0x0d050c04, 0x0b030a02, 0x09010800);
    /* Word 4 * k + l of the result = word 8 * l + k (register k, lane l). */
    const __m512i order = _mm512_set_epi64(0x001f0017000f0007LL, 0x001e0016000e0006LL,
                                           0x001d0015000d0005LL, 0x001c0014000c0004LL,
                                           0x001b0013000b0003LL, 0x001a0012000a0002LL,
                                           0x0019001100090001LL, 0x0018001000080000LL);
    const __m512i m4 = _mm512_set1_epi8(0x0f);
    const __m512i m2 = _mm512_set1_epi8(0x33);
    const __m512i m1 = _mm512_set1_epi8(0x55);
    __m512i a[8], t[8], u[8];

    NSHUF_UNROLL(8)
    for (size_t k = 0; k < 8; k++)
        a[k] = _mm512_shuffle_epi8(
            nshuf_zz_enc_avx512(zz, 1, _mm512_loadu_si512((const void *)(in + k * 64)), center), pairs);

    /* 8x8 word transpose in each lane: z[m] = bytes m, m + 8, ... of the input. */
    NSHUF_UNROLL(4)
    for (size_t k = 0; k < 8; k += 2) {
        t[k]     = _mm512_unpacklo_epi16(a[k], a[k + 1]);
        t[k + 1] = _mm512_unpackhi_epi16(a[k], a[k + 1]);
    }
    NSHUF_UNROLL(2)
    for (size_t k = 0; k < 8; k += 4) {
        u[k]     = _mm512_unpacklo_epi32(t[k], t[k + 2]);
        u[k + 1] = _mm512_unpackhi_epi32(t[k], t[k + 2]);
        u[k + 2] = _mm512_unpacklo_epi32(t[k + 1], t[k + 3]);
        u[k + 3] = _mm512_unpackhi_epi32(t[k + 1], t[k + 3]);
    }
    NSHUF_UNROLL(4)
    for (size_t k = 0; k < 4; k++) {
        z[2 * k]     = _mm512_unpacklo_epi64(u[k], u[k + 4]);
        z[2 * k + 1] = _mm512_unpackhi_epi64(u[k], u[k + 4]);
    }

    /* 8x8 bit transpose across the registers: bit m of z[b] = bit b of byte m. */
    NSHUF_UNROLL(4)
    for (size_t k = 0; k < 4; k++)
        NSHUF_BITSWAP_AVX512(z[k], z[k + 4], 4, m4);
    NSHUF_UNROLL(2)
    for (size_t k = 0; k < 8; k += 4) {
        NSHUF_BITSWAP_AVX512(z[k], z[k + 2], 2, m2);
        NSHUF_BITSWAP_AVX512(z[k + 1], z[k + 3], 2, m2);
    }
    NSHUF_UNROLL(4)
    for (size_t k = 0; k < 8; k += 2)
        NSHUF_BITSWAP_AVX512(z[k], z[k + 1], 1, m1);

    NSHUF_UNROLL(8)
    for (size_t b = 0; b < 8; b++)
        z[b] = _mm512_permutexvar_epi16(order, z[b]);
}

NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE void nshuf_trans_bit_avx512bw_body(uint8_t *NSHUF_RESTRICT out,
                                                const uint8_t *NSHUF_RESTRICT in,
                                                size_t n, size_t plane_stride,
                                                int zz, uint64_t center) {
    const size_t p = n / 8;
    const __m512i c0 = _mm512_set1_epi8(0x01);
    const __m512i c1 = _mm512_set1_epi8(0x02);
    const __m512i c2 = _mm512_set1_epi8(0x04);
    const __m512i c3 = _mm512_set1_epi8(0x08);
    const __m512i c4 = _mm512_set1_epi8(0x10);
    const __m512i c5 = _mm512_set1_epi8(0x20);
    const __m512i c6 = _mm512_set1_epi8(0x40);
    size_t i = 0;
    const size_t lines = p / 64;

    if (lines >= 4 && NSHUF_PLANES_SHARE_SETS(plane_stride)) {
        /* Skewed stores (NSHUF_PLANES_SHARE_SETS) from a 4-line ring of tiles. */
        NSHUF_ALIGN64 uint8_t ring[4][8][64];
        for (size_t t = 0; t < lines + 3; t++) {
            if (t < lines) {
                __m512i z[8];
                nshuf_trans_bit_line_avx512bw(z, in + t * 512, zz, center);
                NSHUF_UNROLL(8)
                for (size_t b = 0; b < 8; b++)
                    _mm512_store_si512((void *)ring[t & 3][b], z[b]);
            }
            NSHUF_SKEW_FLUSH(t, lines, _mm512_storeu_si512((void *)(out + b * plane_stride + l * 64),
                                                           _mm512_load_si512((const void *)ring[l & 3][b])));
        }
        i = lines * 64;
    } else {
        for (; i + 64 <= p; i += 64) {
            __m512i z[8];
            nshuf_trans_bit_line_avx512bw(z, in + i * 8, zz, center);
            NSHUF_UNROLL(8)
            for (size_t b = 0; b < 8; b++)
                _mm512_storeu_si512((void *)(out + b * plane_stride + i), z[b]);
        }
    }
    for (; i + 8 <= p; i += 8) {
        const __m512i a = nshuf_zz_enc_avx512(zz, 1, _mm512_loadu_si512((const void *)(in + i * 8)), center);
        nshuf_store64(out + 0 * plane_stride + i, (uint64_t)_mm512_test_epi8_mask(a, c0));
        nshuf_store64(out + 1 * plane_stride + i, (uint64_t)_mm512_test_epi8_mask(a, c1));
        nshuf_store64(out + 2 * plane_stride + i, (uint64_t)_mm512_test_epi8_mask(a, c2));
        nshuf_store64(out + 3 * plane_stride + i, (uint64_t)_mm512_test_epi8_mask(a, c3));
        nshuf_store64(out + 4 * plane_stride + i, (uint64_t)_mm512_test_epi8_mask(a, c4));
        nshuf_store64(out + 5 * plane_stride + i, (uint64_t)_mm512_test_epi8_mask(a, c5));
        nshuf_store64(out + 6 * plane_stride + i, (uint64_t)_mm512_test_epi8_mask(a, c6));
        nshuf_store64(out + 7 * plane_stride + i, (uint64_t)_mm512_movepi8_mask(a));
    }
    if (i < p) {
        const __mmask8 km = (__mmask8)((1U << (p - i)) - 1U);
        const __m512i a = nshuf_zz_enc_avx512(zz, 1, _mm512_maskz_loadu_epi64(km, (const void *)(in + i * 8)), center);
        _mm_mask_storeu_epi8(out + 0 * plane_stride + i, km, _mm_set_epi64x(0, (long long)_mm512_test_epi8_mask(a, c0)));
        _mm_mask_storeu_epi8(out + 1 * plane_stride + i, km, _mm_set_epi64x(0, (long long)_mm512_test_epi8_mask(a, c1)));
        _mm_mask_storeu_epi8(out + 2 * plane_stride + i, km, _mm_set_epi64x(0, (long long)_mm512_test_epi8_mask(a, c2)));
        _mm_mask_storeu_epi8(out + 3 * plane_stride + i, km, _mm_set_epi64x(0, (long long)_mm512_test_epi8_mask(a, c3)));
        _mm_mask_storeu_epi8(out + 4 * plane_stride + i, km, _mm_set_epi64x(0, (long long)_mm512_test_epi8_mask(a, c4)));
        _mm_mask_storeu_epi8(out + 5 * plane_stride + i, km, _mm_set_epi64x(0, (long long)_mm512_test_epi8_mask(a, c5)));
        _mm_mask_storeu_epi8(out + 6 * plane_stride + i, km, _mm_set_epi64x(0, (long long)_mm512_test_epi8_mask(a, c6)));
        _mm_mask_storeu_epi8(out + 7 * plane_stride + i, km, _mm_set_epi64x(0, (long long)_mm512_movepi8_mask(a)));
    }
}
NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE void nshuf_trans_bit_avx512bw_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_bit_avx512bw_body, out, in, n, plane_stride, zz, center, 8, 8);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vl") static, nshuf_trans_bit_avx512bw)

#if defined(__GNUC__)
/* Avoid GCC/LLVM vpaddb false dependency chain bugs (llvm-project#65205). */
NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE __m512i nshuf_mask_add_epi8(__m512i src, __mmask64 k, __m512i a, __m512i b) {
    __asm__("vpaddb\t{%3, %2, %0 %{%1%}|%0 %{%1%}, %2, %3}"
            : "+v"(src) : "Yk"(k), "v"(a), "v"(b));
    return src;
}
#else
#define nshuf_mask_add_epi8(src, k, a, b) _mm512_mask_add_epi8((src), (k), (a), (b))
#endif

NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE void nshuf_untrans_bit_avx512bw_impl(uint8_t *NSHUF_RESTRICT out,
                                                  const uint8_t *NSHUF_RESTRICT in,
                                                  size_t n, size_t plane_stride,
                                                  int zz, uint64_t center) {
    const size_t p = n / 8;
    const __m512i c0 = _mm512_set1_epi8(0x01);
    const __m512i c1 = _mm512_set1_epi8(0x02);
    const __m512i c2 = _mm512_set1_epi8(0x04);
    const __m512i c3 = _mm512_set1_epi8(0x08);
    const __m512i c4 = _mm512_set1_epi8(0x10);
    const __m512i c5 = _mm512_set1_epi8(0x20);
    const __m512i c6 = _mm512_set1_epi8(0x40);
    const __m512i c7 = _mm512_set1_epi8(-128);
    size_t i = 0;

    if (p >= 64) {
        NSHUF_ALIGN64 uint64_t tile[8][8];
        for (; i + 64 <= p; i += 64) {
            NSHUF_UNROLL(8)
            for (size_t b = 0; b < 8; b++)
                _mm512_store_si512((void *)tile[b],
                                   _mm512_loadu_si512((const void *)(in + b * plane_stride + i)));
            NSHUF_UNROLL(8)
            for (size_t k = 0; k < 8; k++) {
                __m512i u = _mm512_maskz_mov_epi8((__mmask64)tile[0][k], c0);
                u = nshuf_mask_add_epi8(u, (__mmask64)tile[1][k], u, c1);
                u = nshuf_mask_add_epi8(u, (__mmask64)tile[2][k], u, c2);
                u = nshuf_mask_add_epi8(u, (__mmask64)tile[3][k], u, c3);
                u = nshuf_mask_add_epi8(u, (__mmask64)tile[4][k], u, c4);
                u = nshuf_mask_add_epi8(u, (__mmask64)tile[5][k], u, c5);
                u = nshuf_mask_add_epi8(u, (__mmask64)tile[6][k], u, c6);
                u = nshuf_mask_add_epi8(u, (__mmask64)tile[7][k], u, c7);
                _mm512_storeu_si512((void *)(out + (i + k * 8) * 8), nshuf_zz_dec_avx512(zz, 1, u, center));
            }
        }
    }
    for (; i + 8 <= p; i += 8) {
        const __mmask64 a0 = (__mmask64)nshuf_load64(in + 0 * plane_stride + i);
        const __mmask64 a1 = (__mmask64)nshuf_load64(in + 1 * plane_stride + i);
        const __mmask64 a2 = (__mmask64)nshuf_load64(in + 2 * plane_stride + i);
        const __mmask64 a3 = (__mmask64)nshuf_load64(in + 3 * plane_stride + i);
        const __mmask64 a4 = (__mmask64)nshuf_load64(in + 4 * plane_stride + i);
        const __mmask64 a5 = (__mmask64)nshuf_load64(in + 5 * plane_stride + i);
        const __mmask64 a6 = (__mmask64)nshuf_load64(in + 6 * plane_stride + i);
        const __mmask64 a7 = (__mmask64)nshuf_load64(in + 7 * plane_stride + i);
        __m512i u = _mm512_maskz_mov_epi8(a0, c0);
        u = nshuf_mask_add_epi8(u, a1, u, c1);
        u = nshuf_mask_add_epi8(u, a2, u, c2);
        u = nshuf_mask_add_epi8(u, a3, u, c3);
        u = nshuf_mask_add_epi8(u, a4, u, c4);
        u = nshuf_mask_add_epi8(u, a5, u, c5);
        u = nshuf_mask_add_epi8(u, a6, u, c6);
        u = nshuf_mask_add_epi8(u, a7, u, c7);
        _mm512_storeu_si512((void *)(out + i * 8), nshuf_zz_dec_avx512(zz, 1, u, center));
    }
    if (i < p) {
        const __mmask8 km = (__mmask8)((1U << (p - i)) - 1U);
        const __mmask64 a0 = (__mmask64)nshuf_mm_cvtsi128_u64(_mm_maskz_loadu_epi8(km, in + 0 * plane_stride + i));
        const __mmask64 a1 = (__mmask64)nshuf_mm_cvtsi128_u64(_mm_maskz_loadu_epi8(km, in + 1 * plane_stride + i));
        const __mmask64 a2 = (__mmask64)nshuf_mm_cvtsi128_u64(_mm_maskz_loadu_epi8(km, in + 2 * plane_stride + i));
        const __mmask64 a3 = (__mmask64)nshuf_mm_cvtsi128_u64(_mm_maskz_loadu_epi8(km, in + 3 * plane_stride + i));
        const __mmask64 a4 = (__mmask64)nshuf_mm_cvtsi128_u64(_mm_maskz_loadu_epi8(km, in + 4 * plane_stride + i));
        const __mmask64 a5 = (__mmask64)nshuf_mm_cvtsi128_u64(_mm_maskz_loadu_epi8(km, in + 5 * plane_stride + i));
        const __mmask64 a6 = (__mmask64)nshuf_mm_cvtsi128_u64(_mm_maskz_loadu_epi8(km, in + 6 * plane_stride + i));
        const __mmask64 a7 = (__mmask64)nshuf_mm_cvtsi128_u64(_mm_maskz_loadu_epi8(km, in + 7 * plane_stride + i));
        __m512i u = _mm512_maskz_mov_epi8(a0, c0);
        u = nshuf_mask_add_epi8(u, a1, u, c1);
        u = nshuf_mask_add_epi8(u, a2, u, c2);
        u = nshuf_mask_add_epi8(u, a3, u, c3);
        u = nshuf_mask_add_epi8(u, a4, u, c4);
        u = nshuf_mask_add_epi8(u, a5, u, c5);
        u = nshuf_mask_add_epi8(u, a6, u, c6);
        u = nshuf_mask_add_epi8(u, a7, u, c7);
        _mm512_mask_storeu_epi64((void *)(out + i * 8), km, nshuf_zz_dec_avx512(zz, 1, u, center));
    }
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vl") static, nshuf_untrans_bit_avx512bw)

NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE void nshuf_trans_byte_2_avx512bw_body(uint8_t *NSHUF_RESTRICT out,
                                                   const uint8_t *NSHUF_RESTRICT in,
                                                   size_t n, size_t plane_stride,
                                                   int zz, uint64_t center) {
    const __m512i mask = _mm512_set1_epi16(0x00ff);
    const __m512i perm = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i a0 = nshuf_zz_enc_avx512(zz, 2, _mm512_loadu_si512((const void *)(in + i * 2)), center);
        const __m512i a1 = nshuf_zz_enc_avx512(zz, 2, _mm512_loadu_si512((const void *)(in + i * 2 + 64)), center);
        const __m512i p0 = _mm512_packus_epi16(_mm512_and_si512(a0, mask), _mm512_and_si512(a1, mask));
        const __m512i p1 = _mm512_packus_epi16(_mm512_srli_epi16(a0, 8),   _mm512_srli_epi16(a1, 8));
        _mm512_storeu_si512((void *)(out + 0 * plane_stride + i), _mm512_permutexvar_epi64(perm, p0));
        _mm512_storeu_si512((void *)(out + 1 * plane_stride + i), _mm512_permutexvar_epi64(perm, p1));
    }
    if (i < n)
        NSHUF_CALL_AVX2(trans_byte_2, out + i, in + i * 2, n - i, plane_stride, zz, center);
}
NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE void nshuf_trans_byte_2_avx512bw_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                                    size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_byte_2_avx512bw_body, out, in, n, plane_stride, zz, center, 1, 2);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vl") static, nshuf_trans_byte_2_avx512bw)

NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE void nshuf_untrans_byte_2_avx512bw_impl(uint8_t *NSHUF_RESTRICT out,
                                                     const uint8_t *NSHUF_RESTRICT in,
                                                     size_t n, size_t plane_stride,
                                                     int zz, uint64_t center) {
    const __m512i perm = _mm512_set_epi64(7, 3, 6, 2, 5, 1, 4, 0);
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i u0 = _mm512_permutexvar_epi64(perm, _mm512_loadu_si512((const void *)(in + 0 * plane_stride + i)));
        const __m512i u1 = _mm512_permutexvar_epi64(perm, _mm512_loadu_si512((const void *)(in + 1 * plane_stride + i)));
        _mm512_storeu_si512((void *)(out + i * 2),      nshuf_zz_dec_avx512(zz, 2, _mm512_unpacklo_epi8(u0, u1), center));
        _mm512_storeu_si512((void *)(out + i * 2 + 64), nshuf_zz_dec_avx512(zz, 2, _mm512_unpackhi_epi8(u0, u1), center));
    }
    if (i < n)
        NSHUF_CALL_AVX2(untrans_byte_2, out + i * 2, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vl") static, nshuf_untrans_byte_2_avx512bw)

NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE void nshuf_trans_byte_4_avx512bw_body(uint8_t *NSHUF_RESTRICT out,
                                                   const uint8_t *NSHUF_RESTRICT in,
                                                   size_t n, size_t plane_stride,
                                                   int zz, uint64_t center) {
    const __m512i shuf = _mm512_set4_epi64(0x0f0b07030e0a0602LL, 0x0d0905010c080400LL,
                                           0x0f0b07030e0a0602LL, 0x0d0905010c080400LL);
    const __m512i perm = _mm512_set_epi32(15, 11, 7, 3, 14, 10, 6, 2, 13, 9, 5, 1, 12, 8, 4, 0);
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i s0 = _mm512_shuffle_epi8(nshuf_zz_enc_avx512(zz, 4, _mm512_loadu_si512((const void *)(in + i * 4 + 64 * 0)), center), shuf);
        const __m512i s1 = _mm512_shuffle_epi8(nshuf_zz_enc_avx512(zz, 4, _mm512_loadu_si512((const void *)(in + i * 4 + 64 * 1)), center), shuf);
        const __m512i s2 = _mm512_shuffle_epi8(nshuf_zz_enc_avx512(zz, 4, _mm512_loadu_si512((const void *)(in + i * 4 + 64 * 2)), center), shuf);
        const __m512i s3 = _mm512_shuffle_epi8(nshuf_zz_enc_avx512(zz, 4, _mm512_loadu_si512((const void *)(in + i * 4 + 64 * 3)), center), shuf);
        const __m512i u0 = _mm512_unpacklo_epi32(s0, s1), u1 = _mm512_unpackhi_epi32(s0, s1);
        const __m512i u2 = _mm512_unpacklo_epi32(s2, s3), u3 = _mm512_unpackhi_epi32(s2, s3);
        _mm512_storeu_si512((void *)(out + 0 * plane_stride + i),
                            _mm512_permutexvar_epi32(perm, _mm512_unpacklo_epi64(u0, u2)));
        _mm512_storeu_si512((void *)(out + 1 * plane_stride + i),
                            _mm512_permutexvar_epi32(perm, _mm512_unpackhi_epi64(u0, u2)));
        _mm512_storeu_si512((void *)(out + 2 * plane_stride + i),
                            _mm512_permutexvar_epi32(perm, _mm512_unpacklo_epi64(u1, u3)));
        _mm512_storeu_si512((void *)(out + 3 * plane_stride + i),
                            _mm512_permutexvar_epi32(perm, _mm512_unpackhi_epi64(u1, u3)));
    }
    if (i < n)
        NSHUF_CALL_AVX2(trans_byte_4, out + i, in + i * 4, n - i, plane_stride, zz, center);
}
NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE void nshuf_trans_byte_4_avx512bw_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                                    size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_byte_4_avx512bw_body, out, in, n, plane_stride, zz, center, 1, 4);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vl") static, nshuf_trans_byte_4_avx512bw)

NSHUF_TARGET("avx512bw,avx512vl")
NSHUF_INLINE void nshuf_untrans_byte_4_avx512bw_impl(uint8_t *NSHUF_RESTRICT out,
                                                     const uint8_t *NSHUF_RESTRICT in,
                                                     size_t n, size_t plane_stride,
                                                     int zz, uint64_t center) {
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i a0 = _mm512_loadu_si512((const void *)(in + 0 * plane_stride + i));
        const __m512i a1 = _mm512_loadu_si512((const void *)(in + 1 * plane_stride + i));
        const __m512i a2 = _mm512_loadu_si512((const void *)(in + 2 * plane_stride + i));
        const __m512i a3 = _mm512_loadu_si512((const void *)(in + 3 * plane_stride + i));
        const __m512i u0 = _mm512_unpacklo_epi8(a0, a1), u1 = _mm512_unpackhi_epi8(a0, a1);
        const __m512i u2 = _mm512_unpacklo_epi8(a2, a3), u3 = _mm512_unpackhi_epi8(a2, a3);
        const __m512i v0 = _mm512_unpacklo_epi16(u0, u2), v1 = _mm512_unpackhi_epi16(u0, u2);
        const __m512i v2 = _mm512_unpacklo_epi16(u1, u3), v3 = _mm512_unpackhi_epi16(u1, u3);
        /* 4x4 transpose of 128-bit lanes across (v0, v1, v2, v3): */
        const __m512i t0 = _mm512_shuffle_i64x2(v0, v1, 0x44); /* [v0.0, v0.1, v1.0, v1.1] */
        const __m512i t1 = _mm512_shuffle_i64x2(v0, v1, 0xee); /* [v0.2, v0.3, v1.2, v1.3] */
        const __m512i t2 = _mm512_shuffle_i64x2(v2, v3, 0x44); /* [v2.0, v2.1, v3.0, v3.1] */
        const __m512i t3 = _mm512_shuffle_i64x2(v2, v3, 0xee); /* [v2.2, v2.3, v3.2, v3.3] */
        _mm512_storeu_si512((void *)(out + i * 4 + 64 * 0), nshuf_zz_dec_avx512(zz, 4, _mm512_shuffle_i64x2(t0, t2, 0x88), center));
        _mm512_storeu_si512((void *)(out + i * 4 + 64 * 1), nshuf_zz_dec_avx512(zz, 4, _mm512_shuffle_i64x2(t0, t2, 0xdd), center));
        _mm512_storeu_si512((void *)(out + i * 4 + 64 * 2), nshuf_zz_dec_avx512(zz, 4, _mm512_shuffle_i64x2(t1, t3, 0x88), center));
        _mm512_storeu_si512((void *)(out + i * 4 + 64 * 3), nshuf_zz_dec_avx512(zz, 4, _mm512_shuffle_i64x2(t1, t3, 0xdd), center));
    }
    if (i < n)
        NSHUF_CALL_AVX2(untrans_byte_4, out + i * 4, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vl") static, nshuf_untrans_byte_4_avx512bw)

#if defined(NEOSHUF_MULTI_TU)
static void nshuf_trans_byte_8_avx512bw_fwd(uint8_t *NSHUF_RESTRICT out,
                                            const uint8_t *NSHUF_RESTRICT in,
                                            size_t n, size_t plane_stride) {
    neoshuf_ops_avx2.trans_byte_8(out, in, n, plane_stride);
}
static void nshuf_untrans_byte_8_avx512bw_fwd(uint8_t *NSHUF_RESTRICT out,
                                              const uint8_t *NSHUF_RESTRICT in,
                                              size_t n, size_t plane_stride) {
    neoshuf_ops_avx2.untrans_byte_8(out, in, n, plane_stride);
}
static void nshuf_trans_byte_8_avx512bw_fwd_zz(uint8_t *NSHUF_RESTRICT out,
                                               const uint8_t *NSHUF_RESTRICT in,
                                               size_t n, size_t plane_stride, uint64_t center) {
    neoshuf_ops_avx2.trans_byte_8_zz(out, in, n, plane_stride, center);
}
static void nshuf_untrans_byte_8_avx512bw_fwd_zz(uint8_t *NSHUF_RESTRICT out,
                                                 const uint8_t *NSHUF_RESTRICT in,
                                                 size_t n, size_t plane_stride, uint64_t center) {
    neoshuf_ops_avx2.untrans_byte_8_zz(out, in, n, plane_stride, center);
}
#else
#define nshuf_trans_byte_8_avx512bw_fwd      nshuf_trans_byte_8_avx2
#define nshuf_untrans_byte_8_avx512bw_fwd    nshuf_untrans_byte_8_avx2
#define nshuf_trans_byte_8_avx512bw_fwd_zz   nshuf_trans_byte_8_avx2_zz
#define nshuf_untrans_byte_8_avx512bw_fwd_zz nshuf_untrans_byte_8_avx2_zz
#endif

NSHUF_OPS_DECL neoshuf_ops_avx512bw = {
    "avx512bw",
    0,
    nshuf_trans_bit_avx512bw,
    nshuf_untrans_bit_avx512bw,
    nshuf_trans_byte_2_avx512bw,
    nshuf_untrans_byte_2_avx512bw,
    nshuf_trans_byte_4_avx512bw,
    nshuf_untrans_byte_4_avx512bw,
    nshuf_trans_byte_8_avx512bw_fwd,
    nshuf_untrans_byte_8_avx512bw_fwd,
    nshuf_trans_bit_avx512bw_zz,
    nshuf_untrans_bit_avx512bw_zz,
    nshuf_trans_byte_2_avx512bw_zz,
    nshuf_untrans_byte_2_avx512bw_zz,
    nshuf_trans_byte_4_avx512bw_zz,
    nshuf_untrans_byte_4_avx512bw_zz,
    nshuf_trans_byte_8_avx512bw_fwd_zz,
    nshuf_untrans_byte_8_avx512bw_fwd_zz
};
#endif /* NEOSHUF_EMIT_AVX512BW */

/* =========================================================================
 * AVX-512VBMI + GFNI kernels
 * ========================================================================= */
#if NEOSHUF_EMIT_AVX512VBMI_GFNI

/* In-register 8x8 transpose of 64-bit qwords across 8 zmm registers (involution). */
NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_transpose_8x8_u64_avx512(__m512i z[8]) {
    const __m512i u0 = _mm512_unpacklo_epi64(z[0], z[1]);
    const __m512i u1 = _mm512_unpackhi_epi64(z[0], z[1]);
    const __m512i u2 = _mm512_unpacklo_epi64(z[2], z[3]);
    const __m512i u3 = _mm512_unpackhi_epi64(z[2], z[3]);
    const __m512i u4 = _mm512_unpacklo_epi64(z[4], z[5]);
    const __m512i u5 = _mm512_unpackhi_epi64(z[4], z[5]);
    const __m512i u6 = _mm512_unpacklo_epi64(z[6], z[7]);
    const __m512i u7 = _mm512_unpackhi_epi64(z[6], z[7]);
    const __m512i t0 = _mm512_shuffle_i64x2(u0, u2, 0x44);
    const __m512i t1 = _mm512_shuffle_i64x2(u0, u2, 0xee);
    const __m512i t2 = _mm512_shuffle_i64x2(u1, u3, 0x44);
    const __m512i t3 = _mm512_shuffle_i64x2(u1, u3, 0xee);
    const __m512i t4 = _mm512_shuffle_i64x2(u4, u6, 0x44);
    const __m512i t5 = _mm512_shuffle_i64x2(u4, u6, 0xee);
    const __m512i t6 = _mm512_shuffle_i64x2(u5, u7, 0x44);
    const __m512i t7 = _mm512_shuffle_i64x2(u5, u7, 0xee);
    z[0] = _mm512_shuffle_i64x2(t0, t4, 0x88);
    z[1] = _mm512_shuffle_i64x2(t2, t6, 0x88);
    z[2] = _mm512_shuffle_i64x2(t0, t4, 0xdd);
    z[3] = _mm512_shuffle_i64x2(t2, t6, 0xdd);
    z[4] = _mm512_shuffle_i64x2(t1, t5, 0x88);
    z[5] = _mm512_shuffle_i64x2(t3, t7, 0x88);
    z[6] = _mm512_shuffle_i64x2(t1, t5, 0xdd);
    z[7] = _mm512_shuffle_i64x2(t3, t7, 0xdd);
}

#define NSHUF_AVX512_CALL_ALL _mm512_set_epi64( \
    0x3f372f271f170f07LL, 0x3e362e261e160e06LL, \
    0x3d352d251d150d05LL, 0x3c342c241c140c04LL, \
    0x3b332b231b130b03LL, 0x3a322a221a120a02LL, \
    0x3931292119110901LL, 0x3830282018100800LL)

/* Bit-transpose 512 input bytes (one 64-byte line of each of the 8 output
   planes) into z[0..7], z[b] = plane b. */
NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_trans_bit_line_avx512vbmi_gfni(__m512i z[8], const uint8_t *in,
                                                       int zz, uint64_t center) {
    const __m512i bswap64 = _mm512_set4_epi64(0x08090a0b0c0d0e0fLL, 0x0001020304050607LL,
                                              0x08090a0b0c0d0e0fLL, 0x0001020304050607LL);
    const __m512i i8 = _mm512_set1_epi64((long long)0x8040201008040201ULL);
    const __m512i c_all = NSHUF_AVX512_CALL_ALL;
    NSHUF_UNROLL(8)
    for (size_t k = 0; k < 8; k++) {
        const __m512i a = nshuf_zz_enc_avx512(zz, 1, _mm512_loadu_si512((const void *)(in + k * 64)), center);
        const __m512i u = _mm512_gf2p8affine_epi64_epi8(i8, _mm512_shuffle_epi8(a, bswap64), 0);
        z[k] = _mm512_permutexvar_epi8(c_all, u);
    }
    nshuf_transpose_8x8_u64_avx512(z);
}

/*
 * Encode bit transpose.  Near a 4 KiB plane_stride (see
 * NSHUF_PLANES_SHARE_SETS) the planes are stored skewed from a register delay
 * line: planes 2-3 one step late, 4-5 two and 6-7 three (12 zmm, no extra
 * memory traffic; 64-bit only so 32-bit's 8 architectural zmm do not spill).
 */
NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_trans_bit_avx512vbmi_gfni_body(uint8_t *NSHUF_RESTRICT out,
                                                       const uint8_t *NSHUF_RESTRICT in,
                                                       size_t n, size_t plane_stride,
                                                       int zz, uint64_t center) {
    const size_t p = n / 8;
    const __m512i bswap64 = _mm512_set4_epi64(0x08090a0b0c0d0e0fLL, 0x0001020304050607LL,
                                              0x08090a0b0c0d0e0fLL, 0x0001020304050607LL);
    const __m512i i8 = _mm512_set1_epi64((long long)0x8040201008040201ULL);
    const __m512i c_all = NSHUF_AVX512_CALL_ALL;
    size_t i = 0;

#if defined(__x86_64__) || defined(_M_X64)
    const size_t lines = p / 64;
#define NSHUF_ST(b, line, v) \
    _mm512_storeu_si512((void *)(out + (b) * plane_stride + (line) * 64), (v))
    if (lines >= 4 && NSHUF_PLANES_SHARE_SETS(plane_stride)) {
        /* d1: planes 2-3 one step old; d2a/d2b: planes 4-5 one/two steps old;
           d3a/d3b/d3c: planes 6-7 one/two/three steps old. */
        __m512i z[8], d1_2, d1_3, d2a_4, d2a_5, d2b_4, d2b_5;
        __m512i d3a_6, d3a_7, d3b_6, d3b_7, d3c_6, d3c_7;
        size_t t;

        nshuf_trans_bit_line_avx512vbmi_gfni(z, in, zz, center);
        NSHUF_ST(0, 0, z[0]); NSHUF_ST(1, 0, z[1]);
        d1_2 = z[2]; d1_3 = z[3]; d2a_4 = z[4]; d2a_5 = z[5]; d3a_6 = z[6]; d3a_7 = z[7];

        nshuf_trans_bit_line_avx512vbmi_gfni(z, in + 512, zz, center);
        NSHUF_ST(0, 1, z[0]); NSHUF_ST(1, 1, z[1]);
        NSHUF_ST(2, 0, d1_2); NSHUF_ST(3, 0, d1_3);
        d1_2 = z[2]; d1_3 = z[3];
        d2b_4 = d2a_4; d2b_5 = d2a_5; d2a_4 = z[4]; d2a_5 = z[5];
        d3b_6 = d3a_6; d3b_7 = d3a_7; d3a_6 = z[6]; d3a_7 = z[7];

        nshuf_trans_bit_line_avx512vbmi_gfni(z, in + 1024, zz, center);
        NSHUF_ST(0, 2, z[0]); NSHUF_ST(1, 2, z[1]);
        NSHUF_ST(2, 1, d1_2); NSHUF_ST(3, 1, d1_3);
        NSHUF_ST(4, 0, d2b_4); NSHUF_ST(5, 0, d2b_5);
        d1_2 = z[2]; d1_3 = z[3];
        d2b_4 = d2a_4; d2b_5 = d2a_5; d2a_4 = z[4]; d2a_5 = z[5];
        d3c_6 = d3b_6; d3c_7 = d3b_7; d3b_6 = d3a_6; d3b_7 = d3a_7; d3a_6 = z[6]; d3a_7 = z[7];

        for (t = 3; t < lines; t++) {
            nshuf_trans_bit_line_avx512vbmi_gfni(z, in + t * 512, zz, center);
            NSHUF_ST(0, t, z[0]); NSHUF_ST(1, t, z[1]);
            NSHUF_ST(2, t - 1, d1_2); NSHUF_ST(3, t - 1, d1_3);
            NSHUF_ST(4, t - 2, d2b_4); NSHUF_ST(5, t - 2, d2b_5);
            NSHUF_ST(6, t - 3, d3c_6); NSHUF_ST(7, t - 3, d3c_7);
            d1_2 = z[2]; d1_3 = z[3];
            d2b_4 = d2a_4; d2b_5 = d2a_5; d2a_4 = z[4]; d2a_5 = z[5];
            d3c_6 = d3b_6; d3c_7 = d3b_7; d3b_6 = d3a_6; d3b_7 = d3a_7; d3a_6 = z[6]; d3a_7 = z[7];
        }
        /* Drain: t = lines, lines + 1, lines + 2. */
        NSHUF_ST(2, t - 1, d1_2); NSHUF_ST(3, t - 1, d1_3);
        NSHUF_ST(4, t - 2, d2b_4); NSHUF_ST(5, t - 2, d2b_5);
        NSHUF_ST(6, t - 3, d3c_6); NSHUF_ST(7, t - 3, d3c_7);
        NSHUF_ST(4, t - 1, d2a_4); NSHUF_ST(5, t - 1, d2a_5);
        NSHUF_ST(6, t - 2, d3b_6); NSHUF_ST(7, t - 2, d3b_7);
        NSHUF_ST(6, t - 1, d3a_6); NSHUF_ST(7, t - 1, d3a_7);
        i = lines * 64;
    }
#undef NSHUF_ST
#endif
    for (; i + 64 <= p; i += 64) {
        __m512i z[8];
        nshuf_trans_bit_line_avx512vbmi_gfni(z, in + i * 8, zz, center);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            _mm512_storeu_si512((void *)(out + b * plane_stride + i), z[b]);
    }
    for (; i + 8 <= p; i += 8) {
        const __m512i a = nshuf_zz_enc_avx512(zz, 1, _mm512_loadu_si512((const void *)(in + i * 8)), center);
        const __m512i u = _mm512_gf2p8affine_epi64_epi8(i8, _mm512_shuffle_epi8(a, bswap64), 0);
        const __m512i z = _mm512_permutexvar_epi8(c_all, u);
        NSHUF_ALIGN64 uint64_t q[8];
        _mm512_store_si512((void *)q, z);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            nshuf_store64(out + b * plane_stride + i, q[b]);
    }
    if (i < p) {
        const __mmask8 km = (__mmask8)((1U << (p - i)) - 1U);
        const __m512i a = nshuf_zz_enc_avx512(zz, 1, _mm512_maskz_loadu_epi64(km, (const void *)(in + i * 8)), center);
        const __m512i u = _mm512_gf2p8affine_epi64_epi8(i8, _mm512_shuffle_epi8(a, bswap64), 0);
        const __m512i z = _mm512_permutexvar_epi8(c_all, u);
        NSHUF_ALIGN64 uint64_t q[8];
        _mm512_store_si512((void *)q, z);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            _mm_mask_storeu_epi8(out + b * plane_stride + i, km,
                                 _mm_set_epi64x(0, (long long)q[b]));
    }
}
NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_trans_bit_avx512vbmi_gfni_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                                        size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_bit_avx512vbmi_gfni_body, out, in, n, plane_stride, zz, center, 8, 8);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni") static, nshuf_trans_bit_avx512vbmi_gfni)

NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_untrans_bit_avx512vbmi_gfni_impl(uint8_t *NSHUF_RESTRICT out,
                                                         const uint8_t *NSHUF_RESTRICT in,
                                                         size_t n, size_t plane_stride,
                                                         int zz, uint64_t center) {
    const size_t p = n / 8;
    const __m512i i8 = _mm512_set1_epi64((long long)0x8040201008040201ULL);
    const __m512i c_dec = _mm512_set_epi64(
        0x070f171f272f373fLL, 0x060e161e262e363eLL,
        0x050d151d252d353dLL, 0x040c141c242c343cLL,
        0x030b131b232b333bLL, 0x020a121a222a323aLL,
        0x0109111921293139LL, 0x0008101820283038LL);
    size_t i = 0;

    for (; i + 64 <= p; i += 64) {
        __m512i z[8];
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            z[b] = _mm512_loadu_si512((const void *)(in + b * plane_stride + i));
        nshuf_transpose_8x8_u64_avx512(z);
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++) {
            const __m512i u = _mm512_permutexvar_epi8(c_dec, z[k]);
            _mm512_storeu_si512((void *)(out + (i + k * 8) * 8),
                                nshuf_zz_dec_avx512(zz, 1, _mm512_gf2p8affine_epi64_epi8(i8, u, 0), center));
        }
    }
    if (i + 8 <= p) {
        const __m512i c8 = _mm512_set_epi64(
            0x070f171f474f575fLL, 0x060e161e464e565eLL,
            0x050d151d454d555dLL, 0x040c141c444c545cLL,
            0x030b131b434b535bLL, 0x020a121a424a525aLL,
            0x0109111941495159LL, 0x0008101840485058LL);
        for (; i + 8 <= p; i += 8) {
            const __m128i a0 = _mm_loadl_epi64((const __m128i *)(in + 0 * plane_stride + i));
            const __m128i a1 = _mm_loadl_epi64((const __m128i *)(in + 1 * plane_stride + i));
            const __m128i a2 = _mm_loadl_epi64((const __m128i *)(in + 2 * plane_stride + i));
            const __m128i a3 = _mm_loadl_epi64((const __m128i *)(in + 3 * plane_stride + i));
            const __m128i a4 = _mm_loadl_epi64((const __m128i *)(in + 4 * plane_stride + i));
            const __m128i a5 = _mm_loadl_epi64((const __m128i *)(in + 5 * plane_stride + i));
            const __m128i a6 = _mm_loadl_epi64((const __m128i *)(in + 6 * plane_stride + i));
            const __m128i a7 = _mm_loadl_epi64((const __m128i *)(in + 7 * plane_stride + i));
            const __m256i v0 = NSHUF_MM256_COMBINE(_mm_unpacklo_epi64(a0, a1), _mm_unpacklo_epi64(a2, a3));
            const __m256i v1 = NSHUF_MM256_COMBINE(_mm_unpacklo_epi64(a4, a5), _mm_unpacklo_epi64(a6, a7));
            const __m512i u = _mm512_permutex2var_epi8(_mm512_castsi256_si512(v0), c8,
                                                       _mm512_castsi256_si512(v1));
            _mm512_storeu_si512((void *)(out + i * 8), nshuf_zz_dec_avx512(zz, 1, _mm512_gf2p8affine_epi64_epi8(i8, u, 0), center));
        }
    }
    if (i < p) {
        const __mmask8 km = (__mmask8)((1U << (p - i)) - 1U);
        const __m512i c8 = _mm512_set_epi64(
            0x070f171f474f575fLL, 0x060e161e464e565eLL,
            0x050d151d454d555dLL, 0x040c141c444c545cLL,
            0x030b131b434b535bLL, 0x020a121a424a525aLL,
            0x0109111941495159LL, 0x0008101840485058LL);
        const __m128i a0 = _mm_maskz_loadu_epi8(km, in + 0 * plane_stride + i);
        const __m128i a1 = _mm_maskz_loadu_epi8(km, in + 1 * plane_stride + i);
        const __m128i a2 = _mm_maskz_loadu_epi8(km, in + 2 * plane_stride + i);
        const __m128i a3 = _mm_maskz_loadu_epi8(km, in + 3 * plane_stride + i);
        const __m128i a4 = _mm_maskz_loadu_epi8(km, in + 4 * plane_stride + i);
        const __m128i a5 = _mm_maskz_loadu_epi8(km, in + 5 * plane_stride + i);
        const __m128i a6 = _mm_maskz_loadu_epi8(km, in + 6 * plane_stride + i);
        const __m128i a7 = _mm_maskz_loadu_epi8(km, in + 7 * plane_stride + i);
        const __m256i v0 = NSHUF_MM256_COMBINE(_mm_unpacklo_epi64(a0, a1), _mm_unpacklo_epi64(a2, a3));
        const __m256i v1 = NSHUF_MM256_COMBINE(_mm_unpacklo_epi64(a4, a5), _mm_unpacklo_epi64(a6, a7));
        const __m512i u = _mm512_permutex2var_epi8(_mm512_castsi256_si512(v0), c8,
                                                   _mm512_castsi256_si512(v1));
        _mm512_mask_storeu_epi64((void *)(out + i * 8), km, nshuf_zz_dec_avx512(zz, 1, _mm512_gf2p8affine_epi64_epi8(i8, u, 0), center));
    }
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni") static, nshuf_untrans_bit_avx512vbmi_gfni)

NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_trans_byte_2_avx512vbmi_body(uint8_t *NSHUF_RESTRICT out,
                                                     const uint8_t *NSHUF_RESTRICT in,
                                                     size_t n, size_t plane_stride,
                                                     int zz, uint64_t center) {
    const __m512i idx0 = _mm512_set_epi8(
        126, 124, 122, 120, 118, 116, 114, 112, 110, 108, 106, 104, 102, 100, 98, 96,
        94,  92,  90,  88,  86,  84,  82,  80,  78,  76,  74,  72,  70,  68,  66, 64,
        62,  60,  58,  56,  54,  52,  50,  48,  46,  44,  42,  40,  38,  36,  34, 32,
        30,  28,  26,  24,  22,  20,  18,  16,  14,  12,  10,  8,   6,   4,   2,  0);
    const __m512i idx1 = _mm512_add_epi8(idx0, _mm512_set1_epi8(1));
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i a0 = nshuf_zz_enc_avx512(zz, 2, _mm512_loadu_si512((const void *)(in + i * 2)), center);
        const __m512i a1 = nshuf_zz_enc_avx512(zz, 2, _mm512_loadu_si512((const void *)(in + i * 2 + 64)), center);
        _mm512_storeu_si512((void *)(out + 0 * plane_stride + i), _mm512_permutex2var_epi8(a0, idx0, a1));
        _mm512_storeu_si512((void *)(out + 1 * plane_stride + i), _mm512_permutex2var_epi8(a0, idx1, a1));
    }
    if (i < n)
        NSHUF_CALL_AVX2(trans_byte_2, out + i, in + i * 2, n - i, plane_stride, zz, center);
}
NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_trans_byte_2_avx512vbmi_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                                      size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_byte_2_avx512vbmi_body, out, in, n, plane_stride, zz, center, 1, 2);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni") static, nshuf_trans_byte_2_avx512vbmi)

NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_untrans_byte_2_avx512vbmi_impl(uint8_t *NSHUF_RESTRICT out,
                                                       const uint8_t *NSHUF_RESTRICT in,
                                                       size_t n, size_t plane_stride,
                                                       int zz, uint64_t center) {
    const __m512i dec0 = _mm512_set_epi8(
        95, 31, 94, 30, 93, 29, 92, 28, 91, 27, 90, 26, 89, 25, 88, 24,
        87, 23, 86, 22, 85, 21, 84, 20, 83, 19, 82, 18, 81, 17, 80, 16,
        79, 15, 78, 14, 77, 13, 76, 12, 75, 11, 74, 10, 73, 9,  72, 8,
        71, 7,  70, 6,  69, 5,  68, 4,  67, 3,  66, 2,  65, 1,  64, 0);
    const __m512i dec1 = _mm512_add_epi8(dec0, _mm512_set1_epi8(32));
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i b0 = _mm512_loadu_si512((const void *)(in + 0 * plane_stride + i));
        const __m512i b1 = _mm512_loadu_si512((const void *)(in + 1 * plane_stride + i));
        _mm512_storeu_si512((void *)(out + i * 2),      nshuf_zz_dec_avx512(zz, 2, _mm512_permutex2var_epi8(b0, dec0, b1), center));
        _mm512_storeu_si512((void *)(out + i * 2 + 64), nshuf_zz_dec_avx512(zz, 2, _mm512_permutex2var_epi8(b0, dec1, b1), center));
    }
    if (i < n)
        NSHUF_CALL_AVX2(untrans_byte_2, out + i * 2, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni") static, nshuf_untrans_byte_2_avx512vbmi)

NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_trans_byte_4_avx512vbmi_body(uint8_t *NSHUF_RESTRICT out,
                                                     const uint8_t *NSHUF_RESTRICT in,
                                                     size_t n, size_t plane_stride,
                                                     int zz, uint64_t center) {
    const __m512i idx01 = _mm512_set_epi8(
        125, 121, 117, 113, 109, 105, 101, 97,  93,  89,  85,  81,  77,  73,  69,  65,
        61,  57,  53,  49,  45,  41,  37,  33,  29,  25,  21,  17,  13,  9,   5,   1,
        124, 120, 116, 112, 108, 104, 100, 96,  92,  88,  84,  80,  76,  72,  68,  64,
        60,  56,  52,  48,  44,  40,  36,  32,  28,  24,  20,  16,  12,  8,   4,   0);
    const __m512i idx23 = _mm512_add_epi8(idx01, _mm512_set1_epi8(2));
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i a0 = nshuf_zz_enc_avx512(zz, 4, _mm512_loadu_si512((const void *)(in + i * 4 + 64 * 0)), center);
        const __m512i a1 = nshuf_zz_enc_avx512(zz, 4, _mm512_loadu_si512((const void *)(in + i * 4 + 64 * 1)), center);
        const __m512i a2 = nshuf_zz_enc_avx512(zz, 4, _mm512_loadu_si512((const void *)(in + i * 4 + 64 * 2)), center);
        const __m512i a3 = nshuf_zz_enc_avx512(zz, 4, _mm512_loadu_si512((const void *)(in + i * 4 + 64 * 3)), center);
        const __m512i t01 = _mm512_permutex2var_epi8(a0, idx01, a1);
        const __m512i u01 = _mm512_permutex2var_epi8(a2, idx01, a3);
        const __m512i t23 = _mm512_permutex2var_epi8(a0, idx23, a1);
        const __m512i u23 = _mm512_permutex2var_epi8(a2, idx23, a3);
        _mm512_storeu_si512((void *)(out + 0 * plane_stride + i), _mm512_shuffle_i64x2(t01, u01, 0x44));
        _mm512_storeu_si512((void *)(out + 1 * plane_stride + i), _mm512_shuffle_i64x2(t01, u01, 0xee));
        _mm512_storeu_si512((void *)(out + 2 * plane_stride + i), _mm512_shuffle_i64x2(t23, u23, 0x44));
        _mm512_storeu_si512((void *)(out + 3 * plane_stride + i), _mm512_shuffle_i64x2(t23, u23, 0xee));
    }
    if (i < n)
        NSHUF_CALL_AVX2(trans_byte_4, out + i, in + i * 4, n - i, plane_stride, zz, center);
}
NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_trans_byte_4_avx512vbmi_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                                      size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_byte_4_avx512vbmi_body, out, in, n, plane_stride, zz, center, 1, 4);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni") static, nshuf_trans_byte_4_avx512vbmi)

NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_untrans_byte_4_avx512vbmi_impl(uint8_t *NSHUF_RESTRICT out,
                                                       const uint8_t *NSHUF_RESTRICT in,
                                                       size_t n, size_t plane_stride,
                                                       int zz, uint64_t center) {
    const __m512i dec0 = _mm512_set_epi8(
        111, 79, 47, 15, 110, 78, 46, 14, 109, 77, 45, 13, 108, 76, 44, 12,
        107, 75, 43, 11, 106, 74, 42, 10, 105, 73, 41, 9,  104, 72, 40, 8,
        103, 71, 39, 7,  102, 70, 38, 6,  101, 69, 37, 5,  100, 68, 36, 4,
        99,  67, 35, 3,  98,  66, 34, 2,  97,  65, 33, 1,  96,  64, 32, 0);
    const __m512i dec1 = _mm512_add_epi8(dec0, _mm512_set1_epi8(16));
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        const __m512i p0 = _mm512_loadu_si512((const void *)(in + 0 * plane_stride + i));
        const __m512i p1 = _mm512_loadu_si512((const void *)(in + 1 * plane_stride + i));
        const __m512i p2 = _mm512_loadu_si512((const void *)(in + 2 * plane_stride + i));
        const __m512i p3 = _mm512_loadu_si512((const void *)(in + 3 * plane_stride + i));
        const __m512i t01 = _mm512_shuffle_i64x2(p0, p1, 0x44);
        const __m512i u01 = _mm512_shuffle_i64x2(p0, p1, 0xee);
        const __m512i t23 = _mm512_shuffle_i64x2(p2, p3, 0x44);
        const __m512i u23 = _mm512_shuffle_i64x2(p2, p3, 0xee);
        _mm512_storeu_si512((void *)(out + i * 4 + 64 * 0), nshuf_zz_dec_avx512(zz, 4, _mm512_permutex2var_epi8(t01, dec0, t23), center));
        _mm512_storeu_si512((void *)(out + i * 4 + 64 * 1), nshuf_zz_dec_avx512(zz, 4, _mm512_permutex2var_epi8(t01, dec1, t23), center));
        _mm512_storeu_si512((void *)(out + i * 4 + 64 * 2), nshuf_zz_dec_avx512(zz, 4, _mm512_permutex2var_epi8(u01, dec0, u23), center));
        _mm512_storeu_si512((void *)(out + i * 4 + 64 * 3), nshuf_zz_dec_avx512(zz, 4, _mm512_permutex2var_epi8(u01, dec1, u23), center));
    }
    if (i < n)
        NSHUF_CALL_AVX2(untrans_byte_4, out + i * 4, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni") static, nshuf_untrans_byte_4_avx512vbmi)

NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_trans_byte_8_line_avx512vbmi(__m512i z[8], const uint8_t *in,
                                                     int zz, uint64_t center) {
    const __m512i c_all = NSHUF_AVX512_CALL_ALL;
    NSHUF_UNROLL(8)
    for (size_t k = 0; k < 8; k++)
        z[k] = _mm512_permutexvar_epi8(c_all, nshuf_zz_enc_avx512(zz, 8, _mm512_loadu_si512((const void *)(in + k * 64)), center));
    nshuf_transpose_8x8_u64_avx512(z);
}

NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_trans_byte_8_avx512vbmi_body(uint8_t *NSHUF_RESTRICT out,
                                                     const uint8_t *NSHUF_RESTRICT in,
                                                     size_t n, size_t plane_stride,
                                                     int zz, uint64_t center) {
    size_t i = 0;

#if defined(__x86_64__) || defined(_M_X64)
    const size_t lines = n / 64;
#define NSHUF_ST(b, line, v) \
    _mm512_storeu_si512((void *)(out + (b) * plane_stride + (line) * 64), (v))
    if (lines >= 4 && NSHUF_PLANES_SHARE_SETS(plane_stride)) {
        __m512i z[8], d1_2, d1_3, d2a_4, d2a_5, d2b_4, d2b_5;
        __m512i d3a_6, d3a_7, d3b_6, d3b_7, d3c_6, d3c_7;
        size_t t;

        nshuf_trans_byte_8_line_avx512vbmi(z, in, zz, center);
        NSHUF_ST(0, 0, z[0]); NSHUF_ST(1, 0, z[1]);
        d1_2 = z[2]; d1_3 = z[3]; d2a_4 = z[4]; d2a_5 = z[5]; d3a_6 = z[6]; d3a_7 = z[7];

        nshuf_trans_byte_8_line_avx512vbmi(z, in + 512, zz, center);
        NSHUF_ST(0, 1, z[0]); NSHUF_ST(1, 1, z[1]);
        NSHUF_ST(2, 0, d1_2); NSHUF_ST(3, 0, d1_3);
        d1_2 = z[2]; d1_3 = z[3];
        d2b_4 = d2a_4; d2b_5 = d2a_5; d2a_4 = z[4]; d2a_5 = z[5];
        d3b_6 = d3a_6; d3b_7 = d3a_7; d3a_6 = z[6]; d3a_7 = z[7];

        nshuf_trans_byte_8_line_avx512vbmi(z, in + 1024, zz, center);
        NSHUF_ST(0, 2, z[0]); NSHUF_ST(1, 2, z[1]);
        NSHUF_ST(2, 1, d1_2); NSHUF_ST(3, 1, d1_3);
        NSHUF_ST(4, 0, d2b_4); NSHUF_ST(5, 0, d2b_5);
        d1_2 = z[2]; d1_3 = z[3];
        d2b_4 = d2a_4; d2b_5 = d2a_5; d2a_4 = z[4]; d2a_5 = z[5];
        d3c_6 = d3b_6; d3c_7 = d3b_7; d3b_6 = d3a_6; d3b_7 = d3a_7; d3a_6 = z[6]; d3a_7 = z[7];

        for (t = 3; t < lines; t++) {
            nshuf_trans_byte_8_line_avx512vbmi(z, in + t * 512, zz, center);
            NSHUF_ST(0, t, z[0]); NSHUF_ST(1, t, z[1]);
            NSHUF_ST(2, t - 1, d1_2); NSHUF_ST(3, t - 1, d1_3);
            NSHUF_ST(4, t - 2, d2b_4); NSHUF_ST(5, t - 2, d2b_5);
            NSHUF_ST(6, t - 3, d3c_6); NSHUF_ST(7, t - 3, d3c_7);
            d1_2 = z[2]; d1_3 = z[3];
            d2b_4 = d2a_4; d2b_5 = d2a_5; d2a_4 = z[4]; d2a_5 = z[5];
            d3c_6 = d3b_6; d3c_7 = d3b_7; d3b_6 = d3a_6; d3b_7 = d3a_7; d3a_6 = z[6]; d3a_7 = z[7];
        }
        NSHUF_ST(2, t - 1, d1_2); NSHUF_ST(3, t - 1, d1_3);
        NSHUF_ST(4, t - 2, d2b_4); NSHUF_ST(5, t - 2, d2b_5);
        NSHUF_ST(6, t - 3, d3c_6); NSHUF_ST(7, t - 3, d3c_7);
        NSHUF_ST(4, t - 1, d2a_4); NSHUF_ST(5, t - 1, d2a_5);
        NSHUF_ST(6, t - 2, d3b_6); NSHUF_ST(7, t - 2, d3b_7);
        NSHUF_ST(6, t - 1, d3a_6); NSHUF_ST(7, t - 1, d3a_7);
        i = lines * 64;
    }
#undef NSHUF_ST
#endif
    for (; i + 64 <= n; i += 64) {
        __m512i z[8];
        nshuf_trans_byte_8_line_avx512vbmi(z, in + i * 8, zz, center);
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            _mm512_storeu_si512((void *)(out + b * plane_stride + i), z[b]);
    }
    if (i < n)
        NSHUF_CALL_AVX2(trans_byte_8, out + i, in + i * 8, n - i, plane_stride, zz, center);
}
NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_trans_byte_8_avx512vbmi_impl(uint8_t *NSHUF_RESTRICT out, const uint8_t *NSHUF_RESTRICT in,
                                                      size_t n, size_t plane_stride, int zz, uint64_t center) {
    NSHUF_PEEL_TO_LINE(nshuf_trans_byte_8_avx512vbmi_body, out, in, n, plane_stride, zz, center, 1, 8);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni") static, nshuf_trans_byte_8_avx512vbmi)

NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni")
NSHUF_INLINE void nshuf_untrans_byte_8_avx512vbmi_impl(uint8_t *NSHUF_RESTRICT out,
                                                       const uint8_t *NSHUF_RESTRICT in,
                                                       size_t n, size_t plane_stride,
                                                       int zz, uint64_t center) {
    const __m512i c_all = NSHUF_AVX512_CALL_ALL;
    size_t i = 0;
    for (; i + 64 <= n; i += 64) {
        __m512i z[8];
        NSHUF_UNROLL(8)
        for (size_t b = 0; b < 8; b++)
            z[b] = _mm512_loadu_si512((const void *)(in + b * plane_stride + i));
        nshuf_transpose_8x8_u64_avx512(z);
        NSHUF_UNROLL(8)
        for (size_t k = 0; k < 8; k++)
            _mm512_storeu_si512((void *)(out + i * 8 + k * 64), nshuf_zz_dec_avx512(zz, 8, _mm512_permutexvar_epi8(c_all, z[k]), center));
    }
    if (i < n)
        NSHUF_CALL_AVX2(untrans_byte_8, out + i * 8, in + i, n - i, plane_stride, zz, center);
}
NSHUF_KERNEL_PAIR(NSHUF_TARGET("avx512bw,avx512vbmi,avx512vl,gfni") static, nshuf_untrans_byte_8_avx512vbmi)

#undef NSHUF_AVX512_CALL_ALL

NSHUF_OPS_DECL neoshuf_ops_avx512vbmi_gfni = {
    "avx512vbmi_gfni",
    NSHUF_STRIP_DEC,
    nshuf_trans_bit_avx512vbmi_gfni,
    nshuf_untrans_bit_avx512vbmi_gfni,
    nshuf_trans_byte_2_avx512vbmi,
    nshuf_untrans_byte_2_avx512vbmi,
    nshuf_trans_byte_4_avx512vbmi,
    nshuf_untrans_byte_4_avx512vbmi,
    nshuf_trans_byte_8_avx512vbmi,
    nshuf_untrans_byte_8_avx512vbmi,
    nshuf_trans_bit_avx512vbmi_gfni_zz,
    nshuf_untrans_bit_avx512vbmi_gfni_zz,
    nshuf_trans_byte_2_avx512vbmi_zz,
    nshuf_untrans_byte_2_avx512vbmi_zz,
    nshuf_trans_byte_4_avx512vbmi_zz,
    nshuf_untrans_byte_4_avx512vbmi_zz,
    nshuf_trans_byte_8_avx512vbmi_zz,
    nshuf_untrans_byte_8_avx512vbmi_zz
};
#endif /* NEOSHUF_EMIT_AVX512VBMI_GFNI */

#define NEOSHUF_HAVE_X86 1
#else
#define NEOSHUF_HAVE_X86 0
#define NEOSHUF_HAVE_AVX512VBMI_GFNI 0
#define NEOSHUF_HAVE_AVX512BW 0
#define NEOSHUF_HAVE_AVX2_GFNI 0
#define NEOSHUF_HAVE_AVX2 0
#define NEOSHUF_HAVE_SSE2 0
#endif

#endif /* NEOSHUF_X86_H */
