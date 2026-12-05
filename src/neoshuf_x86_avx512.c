/*
 * Multi-TU compilation unit for AVX-512BW (+ AVX-512VBMI+GFNI) kernels.
 * Compile alongside src/neoshuf.c and src/neoshuf_x86_avx2.c with
 * -DNEOSHUF_MULTI_TU (e.g. MSVC: /DNEOSHUF_MULTI_TU /arch:AVX512).
 *
 * SPDX-License-Identifier: MIT
 */
#include "neoshuf_internal.h"

#if defined(NEOSHUF_MULTI_TU) && \
    (defined(__i386__) || defined(__x86_64__) || defined(_M_IX86) || defined(_M_X64))
#define NEOSHUF_BUILD_TU_AVX512 1
#include "neoshuf_x86.h"
#else
typedef int neoshuf_x86_avx512_unused_t;
#endif
