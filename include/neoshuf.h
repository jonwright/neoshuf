/*
 * neoshuf - Portable multi-architecture SIMD bitshuffle C library.
 * Wire-format compatible with kiyo-masui/bitshuffle and kalcutter/bitshuffle (kcb).
 *
 * SPDX-License-Identifier: MIT
 */
#ifndef NEOSHUF_H
#define NEOSHUF_H

#include <stddef.h>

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
 * Return the active runtime backend name (e.g. "avx512vbmi_gfni", "avx2_gfni",
 * "avx2", "sse2", "neon", "vsx", "scalar").
 */
const char *neoshuf_backend_name(void);

#ifdef __cplusplus
}
#endif

#endif /* NEOSHUF_H */
