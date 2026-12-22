/*
 * neoshuf - Portable multi-architecture SIMD bitshuffle C library.
 * Wire-format compatible with kiyo-masui/bitshuffle and kalcutter/bitshuffle (kcb).
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef NEOSHUF_H
#define NEOSHUF_H

/* Release version: edit these three numbers, the rest follows. */
#define NEOSHUF_VERSION_MAJOR 0
#define NEOSHUF_VERSION_MINOR 0
#define NEOSHUF_VERSION_PATCH 2

/* For #if: 10000 * major + 100 * minor + patch. */
#define NEOSHUF_VERSION_NUMBER \
    (NEOSHUF_VERSION_MAJOR * 10000 + NEOSHUF_VERSION_MINOR * 100 + NEOSHUF_VERSION_PATCH)

/* "major.minor.patch" */
#define NEOSHUF_STR_(x) #x
#define NEOSHUF_STR(x) NEOSHUF_STR_(x)
#define NEOSHUF_VERSION \
    NEOSHUF_STR(NEOSHUF_VERSION_MAJOR) "." \
    NEOSHUF_STR(NEOSHUF_VERSION_MINOR) "." \
    NEOSHUF_STR(NEOSHUF_VERSION_PATCH)

#include <stddef.h>
#if defined(_MSC_VER) && _MSC_VER < 1600
typedef unsigned __int64 neoshuf_uint64_t;
#else
#include <stdint.h>
typedef uint64_t neoshuf_uint64_t;
#endif

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Transpose bits for compression.
 *
 * `size` is the number of elements (must be a multiple of 8).
 * `elem_size` is the element width in bytes.
 * `scratch`, when required (`elem_size > 1`), points to a buffer of at least
 * `size * elem_size` bytes.
 *
 * Returns 0 on success, -1 on invalid arguments (`size & 7` or NULL `scratch`
 * when `elem_size > 1`).
 */
int neoshuf_encode_block(char *out, const char *in, char *scratch,
                         size_t size, size_t elem_size);

/*
 * Inverse of neoshuf_encode_block().
 */
int neoshuf_decode_block(char *out, const char *in, char *scratch,
                         size_t size, size_t elem_size);

/*
 * neoshuf_encode_block() with a per-element centre + zigzag applied on the
 * fly, in the unsigned arithmetic of the element (N = 8 * elem_size bits,
 * modulo 2^N; `center` is truncated to N bits):
 *
 *   d = x - center
 *   z = (d << 1) ^ (0 - (d >> (N - 1)))
 *
 * then z is bitshuffled exactly as neoshuf_encode_block() does.  Elements are
 * read in native byte order.  Each element depends only on itself and
 * `center` (no prefix sum).  The zigzag is always applied, so center = 0 does
 * not reproduce neoshuf_encode_block().
 *
 * `elem_size` must be 1, 2, 4 or 8; other sizes return -1.  The other
 * arguments and errors are as for neoshuf_encode_block().  `in` is not
 * modified.
 */
int neoshuf_encode_block_zz(char *out, const char *in, char *scratch,
                            size_t size, size_t elem_size, neoshuf_uint64_t center);

/*
 * Inverse of neoshuf_encode_block_zz(): unbitshuffle, then
 * x = ((z >> 1) ^ (0 - (z & 1))) + center.
 */
int neoshuf_decode_block_zz(char *out, const char *in, char *scratch,
                            size_t size, size_t elem_size, neoshuf_uint64_t center);

/*
 * Return the active runtime backend name (e.g. "avx512vbmi_gfni", "avx2_gfni",
 * "avx2", "sse2", "neon", "vsx", "scalar").
 */
const char *neoshuf_backend_name(void);

/*
 * Return the version the library was compiled as.  It differs from
 * NEOSHUF_VERSION when the caller was compiled with the header of another
 * version.
 */
const char *neoshuf_version(void);

#ifdef __cplusplus
}
#endif

#endif /* NEOSHUF_H */
