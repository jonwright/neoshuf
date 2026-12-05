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
 * Kernel operations table.
 *
 * `trans_bit` / `untrans_bit` operate on `n` elements (bytes, multiple of 8):
 *   each chunk writes/reads `n / 8` contiguous bytes to/from each of 8 planes
 *   spaced `plane_stride` bytes apart (`plane_stride >= n / 8`).
 *
 * `trans_byte_{2,4,8}` / `untrans_byte_{2,4,8}` transpose between interleaved
 * `n` elements (`elem_size * n` bytes) and `elem_size` separate byte planes
 * spaced `plane_stride` bytes apart (`plane_stride >= n`).
 */
struct neoshuf_ops {
    const char *name;
    int prefer_strip_mine;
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
};

int neoshuf_tier_count(void);
const char *neoshuf_tier_name(int tier);
int neoshuf_tier_supported(int tier);
int neoshuf_encode_block_tier(int tier, char *out, const char *in, char *scratch,
                              size_t size, size_t elem_size);
int neoshuf_decode_block_tier(int tier, char *out, const char *in, char *scratch,
                              size_t size, size_t elem_size);

#endif /* NEOSHUF_INTERNAL_H */
