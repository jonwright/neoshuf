/*
 * Internal kernel dispatch and tier selection interfaces.
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef NEOSHUF_INTERNAL_H
#define NEOSHUF_INTERNAL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __GNUC__
#define NSHUF_ALIGN64 __attribute__((aligned(64)))
#elif defined(_MSC_VER)
#define NSHUF_ALIGN64 __declspec(align(64))
#else
#define NSHUF_ALIGN64 _Alignas(64)
#endif

#if defined(__GNUC__) || defined(__clang__)
#define NSHUF_INLINE static inline __attribute__((always_inline))
#define NSHUF_NOINLINE __attribute__((noinline))
#define NSHUF_UNLIKELY(x) __builtin_expect(!!(x), 0)
#elif defined(_MSC_VER)
#define NSHUF_INLINE static __forceinline
#define NSHUF_NOINLINE __declspec(noinline)
#define NSHUF_UNLIKELY(x) (x)
#else
#define NSHUF_INLINE static inline
#define NSHUF_NOINLINE
#define NSHUF_UNLIKELY(x) (x)
#endif

#if defined(__clang__)
#define NSHUF_UNROLL(n) _Pragma("clang loop unroll(full)")
#define NSHUF_NO_UNROLL _Pragma("clang loop unroll(disable)")
#elif defined(__GNUC__) && __GNUC__ >= 8
#define NSHUF_PRAGMA_STR_(x) _Pragma(#x)
#define NSHUF_PRAGMA_(x) NSHUF_PRAGMA_STR_(x)
#define NSHUF_UNROLL(n) NSHUF_PRAGMA_(GCC unroll n)
#define NSHUF_NO_UNROLL _Pragma("GCC unroll 1")
#elif defined(__INTEL_COMPILER) || defined(__ICC)
#define NSHUF_PRAGMA_STR_(x) _Pragma(#x)
#define NSHUF_PRAGMA_(x) NSHUF_PRAGMA_STR_(x)
#define NSHUF_UNROLL(n) NSHUF_PRAGMA_(unroll(n))
#define NSHUF_NO_UNROLL _Pragma("nounroll")
#else
#define NSHUF_UNROLL(n)
#define NSHUF_NO_UNROLL
#endif

#if defined(_MSC_VER) && !defined(__clang__)
#define NSHUF_RESTRICT __restrict
#else
#define NSHUF_RESTRICT restrict
#endif

/*
 * Centre + zigzag ("zz") of one `bits`-bit value (bits = 8, 16, 32 or 64) held
 * in the low bits of a uint64_t, and its inverse:
 *   enc: d = x - c;  z = (d << 1) ^ (0 - (d >> (bits - 1)))
 *   dec: x = ((z >> 1) ^ (0 - (z & 1))) + c
 */
NSHUF_INLINE uint64_t nshuf_zz_enc(uint64_t x, uint64_t c, unsigned bits) {
    const uint64_t m = ~(uint64_t)0 >> (64 - bits);
    const uint64_t d = (x - c) & m;
    return ((d << 1) ^ (0 - (d >> (bits - 1)))) & m;
}

NSHUF_INLINE uint64_t nshuf_zz_dec(uint64_t z, uint64_t c, unsigned bits) {
    const uint64_t m = ~(uint64_t)0 >> (64 - bits);
    return (((z >> 1) ^ (0 - (z & 1))) + c) & m;
}

/* Apply nshuf_zz_enc (dec = 0) or nshuf_zz_dec (dec = 1) to `count` native-endian
   elements of `es` bytes (1, 2, 4 or 8) from src to dst (may alias).  No libc. */
NSHUF_INLINE void nshuf_zz_elems(uint8_t *dst, const uint8_t *src, size_t count,
                                 size_t es, uint64_t c, int dec) {
    for (size_t k = 0; k < count; k++, src += es, dst += es) {
        union { uint8_t b[8]; uint8_t u8; uint16_t u16; uint32_t u32; uint64_t u64; } v;
        for (size_t b = 0; b < es; b++)
            v.b[b] = src[b];
        uint64_t x = es == 1 ? v.u8 : es == 2 ? v.u16 : es == 4 ? v.u32 : v.u64;
        x = dec ? nshuf_zz_dec(x, c, (unsigned)(8 * es)) : nshuf_zz_enc(x, c, (unsigned)(8 * es));
        if (es == 1)      v.u8  = (uint8_t)x;
        else if (es == 2) v.u16 = (uint16_t)x;
        else if (es == 4) v.u32 = (uint32_t)x;
        else              v.u64 = x;
        for (size_t b = 0; b < es; b++)
            dst[b] = v.b[b];
    }
}

/* Scalar byte transpose with centre + zigzag: `n` elements of `es` bytes to/from
   `es` byte planes spaced `plane_stride` apart (reference and SIMD tails). */
NSHUF_INLINE void nshuf_zz_trans_bytes(uint8_t *NSHUF_RESTRICT out,
                                       const uint8_t *NSHUF_RESTRICT in,
                                       size_t n, size_t es, size_t plane_stride, uint64_t c) {
    for (size_t i = 0; i < n; i++) {
        uint8_t e[8];
        nshuf_zz_elems(e, in + es * i, 1, es, c, 0);
        for (size_t b = 0; b < es; b++)
            out[b * plane_stride + i] = e[b];
    }
}

NSHUF_INLINE void nshuf_zz_untrans_bytes(uint8_t *NSHUF_RESTRICT out,
                                         const uint8_t *NSHUF_RESTRICT in,
                                         size_t n, size_t es, size_t plane_stride, uint64_t c) {
    for (size_t i = 0; i < n; i++) {
        for (size_t b = 0; b < es; b++)
            out[es * i + b] = in[b * plane_stride + i];
        nshuf_zz_elems(out + es * i, out + es * i, 1, es, c, 1);
    }
}

/*
 * Every kernel is written once, as an always-inline body
 *   <name>_impl(out, in, n, plane_stride, int zz, uint64_t center)
 * and NSHUF_KERNEL_PAIR(attr, name) instantiates it twice: `name` passes the
 * constant zz = 0, so the centre + zigzag code folds away and the plain
 * kernel is the original one; `name_zz` passes zz = 1.  Inside a body,
 * NSHUF_ZZ_CALL calls the matching `f` or `f_zz` (`f` must be one identifier).
 */
#define NSHUF_KERNEL_PAIR(attr, name)                                          \
    attr void name(uint8_t *NSHUF_RESTRICT out,                                \
                   const uint8_t *NSHUF_RESTRICT in,                           \
                   size_t n, size_t plane_stride) {                            \
        name##_impl(out, in, n, plane_stride, 0, 0);                           \
    }                                                                          \
    attr void name##_zz(uint8_t *NSHUF_RESTRICT out,                           \
                        const uint8_t *NSHUF_RESTRICT in,                      \
                        size_t n, size_t plane_stride, uint64_t center) {      \
        name##_impl(out, in, n, plane_stride, 1, center);                      \
    }

#define NSHUF_ZZ_CALL(f, o, i, n, p, zz, c) \
    ((zz) ? f##_zz((o), (i), (n), (p), (c)) : f((o), (i), (n), (p)))

typedef void (*nshuf_kernel_zz_fn)(uint8_t *NSHUF_RESTRICT out,
                                   const uint8_t *NSHUF_RESTRICT in,
                                   size_t n, size_t plane_stride, uint64_t center);

/*
 * Power-of-two block sizes in the encode bit transposes.  A kernel step makes
 * one 64-byte line of each of the 8 output planes.  Stored together, those 8
 * lines fall in one L1D set when plane_stride is (close to) a multiple of
 * 4 KiB: on an 8-way L1D the burst evicts the whole set, including input
 * lines already prefetched, which then miss again (seen as ~30% more L2
 * fills).  Encoding ran 10-30% slower than at nearby non-power-of-two sizes.
 * The x86 SIMD kernels then store the planes skewed: planes 0-1 at step t,
 * 2-3 one step later, 4-5 two and 6-7 three steps later, so a set takes 2
 * lines per step.  The skew is applied only when plane_stride is within 255
 * bytes of a multiple of 4 KiB, where it pays; elsewhere it cost 1-3%.  The
 * AVX-512 VBMI+GFNI kernel keeps the delayed lines in registers; the
 * AVX-512BW and AVX2 ones in a 4-line ring of tiles (NSHUF_SKEW_FLUSH; a
 * register delay line spilled in AVX-512BW).  In the AVX2+GFNI kernel the
 * skew gained nothing, so it is not used there.
 */
#define NSHUF_PLANES_SHARE_SETS(plane_stride) \
    ((plane_stride) >= 4096u - 255u && (((plane_stride) + 255u) & 4095u) < 511u)

/*
 * Encode kernels whose output pointer is not on a 64-byte line: a 64-byte store
 * then straddles two lines.  That alone cost ~15% (glibc malloc returns
 * buffers 16 bytes past a line), and it doubles the number of lines per L1D
 * set in the 4 KiB plane_stride case, undoing most of the skew there.  So the
 * h bytes of each output plane before the next line boundary are done first,
 * by the kernel's own narrow paths, and the rest with line-aligned stores.
 * h must be a multiple of 8 (out 8-byte aligned); the main part must keep at
 * least 256 bytes per plane.  n_per_h: elements per output byte (8 for the
 * bit transpose, 1 for the byte transposes); in_per_h: input bytes per output
 * byte.
 */
#define NSHUF_PEEL_TO_LINE(body, out, in, n, P, zz, c, n_per_h, in_per_h)      \
    do {                                                                       \
        uint8_t *o_ = (out);                                                   \
        const uint8_t *i_ = (in);                                              \
        size_t n_ = (n);                                                       \
        const size_t h_ = (size_t)(0u - (uintptr_t)o_) & 63u;                  \
        if (h_ != 0 && (h_ & 7u) == 0 && n_ >= (h_ + 256u) * (n_per_h)) {      \
            body(o_, i_, h_ * (n_per_h), (P), (zz), (c));                      \
            o_ += h_;                                                          \
            i_ += h_ * (in_per_h);                                             \
            n_ -= h_ * (n_per_h);                                              \
        }                                                                      \
        body(o_, i_, n_, (P), (zz), (c));                                      \
    } while (0)

/*
 * Skewed flush for the tiled kernels (AVX2, AVX-512BW): after step t has
 * filled ring[t & 3], STORE stores plane b, line l from ring[l & 3].  Run for
 * t = 0 .. lines + 2.
 */
#define NSHUF_SKEW_FLUSH(t, lines, STORE)                                      \
    do {                                                                       \
        NSHUF_UNROLL(4)                                                        \
        for (size_t g_ = 0; g_ < 4; g_++) {                                    \
            if ((t) >= g_ && (t) - g_ < (lines)) {                             \
                const size_t l = (t) - g_;                                     \
                for (size_t b = 2 * g_; b < 2 * g_ + 2; b++)                   \
                    STORE;                                                     \
            }                                                                  \
        }                                                                      \
    } while (0)

/*
 * Kernel operations table.
 *
 * `trans_bit` / `untrans_bit` operate on `n` elements (bytes, multiple of 8):
 *   each chunk writes/reads `n / 8` contiguous bytes to/from each of 8 planes
 *   spaced `plane_stride` bytes apart (`plane_stride >= n / 8`).
 *
 * `trans_byte_{2,4,8}` / `untrans_byte_{2,4,8}` transpose between interleaved
 * `n` elements (`elem_size * n` bytes) and `elem_size` separate byte planes
 * spaced `plane_stride` bytes apart (`plane_stride >= n`).
 *
 * The `_zz` twins do the same with centre + zigzag applied to each element of
 * the interleaved side (after loading on encode, before storing on decode);
 * `trans_bit_zz` / `untrans_bit_zz` treat the bytes as elem_size 1 elements.
 */
#define NSHUF_STRIP_ENC 1
#define NSHUF_STRIP_DEC 2

struct neoshuf_ops {
    const char *name;
    int prefer_strip_mine; /* bitmask of NSHUF_STRIP_ENC / NSHUF_STRIP_DEC */
    void (*trans_bit)(uint8_t *NSHUF_RESTRICT out,
                      const uint8_t *NSHUF_RESTRICT in,
                      size_t n, size_t plane_stride);
    void (*untrans_bit)(uint8_t *NSHUF_RESTRICT out,
                        const uint8_t *NSHUF_RESTRICT in,
                        size_t n, size_t plane_stride);
    void (*trans_byte_2)(uint8_t *NSHUF_RESTRICT out,
                         const uint8_t *NSHUF_RESTRICT in,
                         size_t n, size_t plane_stride);
    void (*untrans_byte_2)(uint8_t *NSHUF_RESTRICT out,
                           const uint8_t *NSHUF_RESTRICT in,
                           size_t n, size_t plane_stride);
    void (*trans_byte_4)(uint8_t *NSHUF_RESTRICT out,
                         const uint8_t *NSHUF_RESTRICT in,
                         size_t n, size_t plane_stride);
    void (*untrans_byte_4)(uint8_t *NSHUF_RESTRICT out,
                           const uint8_t *NSHUF_RESTRICT in,
                           size_t n, size_t plane_stride);
    void (*trans_byte_8)(uint8_t *NSHUF_RESTRICT out,
                         const uint8_t *NSHUF_RESTRICT in,
                         size_t n, size_t plane_stride);
    void (*untrans_byte_8)(uint8_t *NSHUF_RESTRICT out,
                           const uint8_t *NSHUF_RESTRICT in,
                           size_t n, size_t plane_stride);
    nshuf_kernel_zz_fn trans_bit_zz, untrans_bit_zz;
    nshuf_kernel_zz_fn trans_byte_2_zz, untrans_byte_2_zz;
    nshuf_kernel_zz_fn trans_byte_4_zz, untrans_byte_4_zz;
    nshuf_kernel_zz_fn trans_byte_8_zz, untrans_byte_8_zz;
};

int neoshuf_tier_count(void);
const char *neoshuf_tier_name(int tier);
int neoshuf_tier_supported(int tier);
int neoshuf_encode_block_tier(int tier, char *out, const char *in, char *scratch,
                              size_t size, size_t elem_size);
int neoshuf_decode_block_tier(int tier, char *out, const char *in, char *scratch,
                              size_t size, size_t elem_size);
int neoshuf_encode_block_zz_tier(int tier, char *out, const char *in, char *scratch,
                                 size_t size, size_t elem_size, uint64_t center);
int neoshuf_decode_block_zz_tier(int tier, char *out, const char *in, char *scratch,
                                 size_t size, size_t elem_size, uint64_t center);

#endif /* NEOSHUF_INTERNAL_H */
