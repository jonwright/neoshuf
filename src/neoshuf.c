/*
 * Dispatcher and L1D strip-mining driver for neoshuf.
 *
 * SPDX-License-Identifier: MIT
 */
#include "neoshuf.h"
#include "neoshuf_internal.h"
#include "neoshuf_scalar.h"
#include "neoshuf_x86.h"
#include "neoshuf_neon.h"
#include "neoshuf_vsx.h"

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#ifndef NSHUF_STRIP_BYTES
#define NSHUF_STRIP_BYTES 16384u
#endif

static const struct neoshuf_ops *const nshuf_tiers[] = {
#if NEOSHUF_HAVE_AVX512VBMI_GFNI
    &neoshuf_ops_avx512vbmi_gfni,
#endif
#if NEOSHUF_HAVE_AVX512BW
    &neoshuf_ops_avx512bw,
#endif
#if NEOSHUF_HAVE_AVX2_GFNI
    &neoshuf_ops_avx2_gfni,
#endif
#if NEOSHUF_HAVE_AVX2
    &neoshuf_ops_avx2,
#endif
#if NEOSHUF_HAVE_SSE2
    &neoshuf_ops_sse2,
#endif
#if NEOSHUF_HAVE_NEON
    &neoshuf_ops_neon,
#endif
#if NEOSHUF_HAVE_VSX
    &neoshuf_ops_vsx,
#endif
    &neoshuf_ops_scalar
};

#define NSHUF_NUM_TIERS ((int)(sizeof(nshuf_tiers) / sizeof(nshuf_tiers[0])))

#if NEOSHUF_HAVE_X86 && defined(_MSC_VER) && !defined(__clang__)
#include <string.h>
static int nshuf_x86_cpuid_tier_supported(const char *name) {
    int info[4];
    unsigned long long xcr0 = 0;
    __cpuid(info, 0);
    int max_leaf = info[0];
    if (max_leaf < 1) return 0;
    __cpuid(info, 1);
    int has_sse2    = (info[3] >> 26) & 1;
    int has_osxsave = (info[2] >> 27) & 1;
    int has_avx     = (info[2] >> 28) & 1;
    if (strcmp(name, "sse2") == 0) return has_sse2;
    if (has_osxsave && has_avx) xcr0 = _xgetbv(0);
    int os_ymm = (xcr0 & 0x6ULL) == 0x6ULL;
    int os_zmm = (xcr0 & 0xe6ULL) == 0xe6ULL;
    int has_avx2 = 0, has_avx512bw = 0, has_avx512vbmi = 0, has_gfni = 0;
    if (max_leaf >= 7) {
        __cpuidex(info, 7, 0);
        has_avx2 = os_ymm && ((info[1] >> 5) & 1);
        /* MSVC /arch:AVX512 enables F(16), DQ(17), CD(28), BW(30), VL(31). */
        const unsigned avx512_base = (1u << 16) | (1u << 17) | (1u << 28) | (1u << 30) | (1u << 31);
        has_avx512bw   = os_zmm && (((unsigned)info[1] & avx512_base) == avx512_base);
        has_avx512vbmi = has_avx512bw && ((info[2] >> 1) & 1);
        has_gfni       = (info[2] >> 8) & 1;
    }
    if (strcmp(name, "avx2") == 0) return has_avx2;
    if (strcmp(name, "avx2_gfni") == 0) return has_avx2 && has_gfni;
    if (strcmp(name, "avx512bw") == 0) return has_avx512bw;
    if (strcmp(name, "avx512vbmi_gfni") == 0) return has_avx512vbmi && has_gfni;
    return 0;
}
#endif

static int nshuf_check_tier_supported(const struct neoshuf_ops *ops) {
    if (ops == &neoshuf_ops_scalar)
        return 1;
#if NEOSHUF_HAVE_NEON
    if (ops == &neoshuf_ops_neon)
        return 1;
#endif
#if NEOSHUF_HAVE_VSX
    if (ops == &neoshuf_ops_vsx)
        return 1;
#endif
#if NEOSHUF_HAVE_X86
#if defined(__GNUC__) || defined(__clang__)
    __builtin_cpu_init();
#if NEOSHUF_HAVE_AVX512VBMI_GFNI
    if (ops == &neoshuf_ops_avx512vbmi_gfni)
        return __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vbmi") &&
               __builtin_cpu_supports("avx512vl") &&
               __builtin_cpu_supports("gfni");
#endif
#if NEOSHUF_HAVE_AVX512BW
    if (ops == &neoshuf_ops_avx512bw)
        return __builtin_cpu_supports("avx512bw") &&
               __builtin_cpu_supports("avx512vl");
#endif
#if NEOSHUF_HAVE_AVX2_GFNI
    if (ops == &neoshuf_ops_avx2_gfni)
        return __builtin_cpu_supports("avx2") &&
               __builtin_cpu_supports("gfni");
#endif
#if NEOSHUF_HAVE_AVX2
    if (ops == &neoshuf_ops_avx2)
        return __builtin_cpu_supports("avx2");
#endif
#if NEOSHUF_HAVE_SSE2
    if (ops == &neoshuf_ops_sse2)
        return __builtin_cpu_supports("sse2");
#endif
#elif defined(_MSC_VER)
    return nshuf_x86_cpuid_tier_supported(ops->name);
#endif
#endif
    return 0;
}

NSHUF_NOINLINE
static const struct neoshuf_ops *nshuf_select_best_ops(void) {
    for (int t = 0; t < NSHUF_NUM_TIERS; t++) {
        if (nshuf_check_tier_supported(nshuf_tiers[t]))
            return nshuf_tiers[t];
    }
    return &neoshuf_ops_scalar;
}

NSHUF_INLINE const struct neoshuf_ops *nshuf_get_ops(void) {
#if defined(__GNUC__) || defined(__clang__)
    static const struct neoshuf_ops *cached = NULL;
    const struct neoshuf_ops *ops = __atomic_load_n(&cached, __ATOMIC_ACQUIRE);
    if (NSHUF_UNLIKELY(!ops)) {
        ops = nshuf_select_best_ops();
        __atomic_store_n(&cached, ops, __ATOMIC_RELEASE);
    }
    return ops;
#elif defined(_MSC_VER)
    static void *volatile cached = NULL;
    const struct neoshuf_ops *ops = (const struct neoshuf_ops *)cached;
    if (NSHUF_UNLIKELY(!ops)) {
        ops = nshuf_select_best_ops();
#if defined(_M_X64) || defined(_M_ARM64)
        (void)_InterlockedCompareExchangePointer(&cached, (void *)ops, NULL);
#else
        (void)_InterlockedCompareExchange((volatile long *)&cached,
                                          (long)(uintptr_t)ops, 0);
#endif
        ops = (const struct neoshuf_ops *)cached;
    }
    return ops;
#else
    static const struct neoshuf_ops *cached = NULL;
    if (!cached)
        cached = nshuf_select_best_ops();
    return cached;
#endif
}

typedef void (*nshuf_byte_fn)(uint8_t *NSHUF_RESTRICT,
                              const uint8_t *NSHUF_RESTRICT,
                              size_t, size_t);

/*
 * Encode/decode drivers, instantiated with zz = 0 (plain bitshuffle) and
 * zz = 1 (centre + zigzag fused into the byte transpose, or into the bit
 * transpose for elem_size 1).
 */
NSHUF_INLINE int nshuf_encode_impl(const struct neoshuf_ops *ops,
                                   char *out_, const char *in_, char *scratch_,
                                   size_t size, size_t elem_size,
                                   int zz, uint64_t center) {
    if (NSHUF_UNLIKELY(size & 7u))
        return -1;

    uint8_t *NSHUF_RESTRICT out = (uint8_t *)out_;
    const uint8_t *NSHUF_RESTRICT in = (const uint8_t *)in_;
    const size_t p_full = size / 8;

    if (elem_size == 1) {
        if (zz)
            ops->trans_bit_zz(out, in, size, p_full, center);
        else
            ops->trans_bit(out, in, size, p_full);
        return 0;
    }
    if (NSHUF_UNLIKELY(!scratch_))
        return -1;

    nshuf_byte_fn byte_fn = NULL;
    nshuf_kernel_zz_fn byte_fn_zz = NULL;
    if (elem_size == 2)      { byte_fn = ops->trans_byte_2; byte_fn_zz = ops->trans_byte_2_zz; }
    else if (elem_size == 4) { byte_fn = ops->trans_byte_4; byte_fn_zz = ops->trans_byte_4_zz; }
    else if (elem_size == 8) { byte_fn = ops->trans_byte_8; byte_fn_zz = ops->trans_byte_8_zz; }

    if (!byte_fn) {
        if (zz)
            return -1;
        nshuf_encode_generic(out, in, size, elem_size);
        return 0;
    }

    if ((ops->prefer_strip_mine & NSHUF_STRIP_ENC) && size >= 512) {
        size_t max_elems = (NSHUF_STRIP_BYTES / elem_size) & ~(size_t)511u;
        if (max_elems < 512)
            max_elems = 512;
        NSHUF_ALIGN64 uint8_t tmp[NSHUF_STRIP_BYTES];
        for (size_t off = 0; off < size; ) {
            size_t chunk = size - off;
            if (chunk > max_elems)
                chunk = max_elems;
            NSHUF_ZZ_CALL(byte_fn, tmp, in + off * elem_size, chunk, chunk, zz, center);
            for (size_t b = 0; b < elem_size; b++)
                ops->trans_bit(out + b * size + off / 8, tmp + b * chunk, chunk, p_full);
            off += chunk;
        }
        return 0;
    }

    uint8_t *NSHUF_RESTRICT scr = (uint8_t *)scratch_;
    NSHUF_ZZ_CALL(byte_fn, scr, in, size, size, zz, center);
    for (size_t b = 0; b < elem_size; b++)
        ops->trans_bit(out + b * size, scr + b * size, size, p_full);
    return 0;
}

NSHUF_NOINLINE
static void nshuf_decode_strip_mine(const struct neoshuf_ops *ops,
                                    nshuf_byte_fn byte_fn,
                                    nshuf_kernel_zz_fn byte_fn_zz,
                                    uint8_t *NSHUF_RESTRICT out,
                                    const uint8_t *NSHUF_RESTRICT in,
                                    size_t size, size_t elem_size,
                                    int zz, uint64_t center) {
    const size_t p_full = size / 8;
    size_t max_elems = (NSHUF_STRIP_BYTES / elem_size) & ~(size_t)511u;
    if (max_elems < 512)
        max_elems = 512;
    NSHUF_ALIGN64 uint8_t tmp[NSHUF_STRIP_BYTES];
    for (size_t off = 0; off < size; ) {
        size_t chunk = size - off;
        if (chunk > max_elems)
            chunk = max_elems;
        for (size_t b = 0; b < elem_size; b++)
            ops->untrans_bit(tmp + b * chunk, in + b * size + off / 8, chunk, p_full);
        NSHUF_ZZ_CALL(byte_fn, out + off * elem_size, tmp, chunk, chunk, zz, center);
        off += chunk;
    }
}

NSHUF_INLINE int nshuf_decode_impl(const struct neoshuf_ops *ops,
                                   char *out_, const char *in_, char *scratch_,
                                   size_t size, size_t elem_size,
                                   int zz, uint64_t center) {
    if (NSHUF_UNLIKELY(size & 7u))
        return -1;

    uint8_t *NSHUF_RESTRICT out = (uint8_t *)out_;
    const uint8_t *NSHUF_RESTRICT in = (const uint8_t *)in_;
    const size_t p_full = size / 8;

    if (elem_size == 1) {
        if (zz)
            ops->untrans_bit_zz(out, in, size, p_full, center);
        else
            ops->untrans_bit(out, in, size, p_full);
        return 0;
    }
    if (NSHUF_UNLIKELY(!scratch_))
        return -1;

    nshuf_byte_fn byte_fn = NULL;
    nshuf_kernel_zz_fn byte_fn_zz = NULL;
    if (elem_size == 2)      { byte_fn = ops->untrans_byte_2; byte_fn_zz = ops->untrans_byte_2_zz; }
    else if (elem_size == 4) { byte_fn = ops->untrans_byte_4; byte_fn_zz = ops->untrans_byte_4_zz; }
    else if (elem_size == 8) { byte_fn = ops->untrans_byte_8; byte_fn_zz = ops->untrans_byte_8_zz; }

    if (!byte_fn) {
        if (zz)
            return -1;
        nshuf_decode_generic(out, in, size, elem_size);
        return 0;
    }

    if ((ops->prefer_strip_mine & NSHUF_STRIP_DEC) && size >= 512 &&
        (size * elem_size > NSHUF_STRIP_BYTES || ((uintptr_t)scratch_ & 63u) != 0)) {
        nshuf_decode_strip_mine(ops, byte_fn, byte_fn_zz, out, in, size, elem_size, zz, center);
        return 0;
    }

    uint8_t *NSHUF_RESTRICT scr = (uint8_t *)scratch_;
    for (size_t b = 0; b < elem_size; b++)
        ops->untrans_bit(scr + b * size, in + b * size, size, p_full);
    NSHUF_ZZ_CALL(byte_fn, out, scr, size, size, zz, center);
    return 0;
}

static int nshuf_encode_with_ops(const struct neoshuf_ops *ops,
                                 char *out, const char *in, char *scratch,
                                 size_t size, size_t elem_size) {
    return nshuf_encode_impl(ops, out, in, scratch, size, elem_size, 0, 0);
}

static int nshuf_decode_with_ops(const struct neoshuf_ops *ops,
                                 char *out, const char *in, char *scratch,
                                 size_t size, size_t elem_size) {
    return nshuf_decode_impl(ops, out, in, scratch, size, elem_size, 0, 0);
}

static int nshuf_encode_zz_with_ops(const struct neoshuf_ops *ops,
                                    char *out, const char *in, char *scratch,
                                    size_t size, size_t elem_size, uint64_t center) {
    return nshuf_encode_impl(ops, out, in, scratch, size, elem_size, 1, center);
}

static int nshuf_decode_zz_with_ops(const struct neoshuf_ops *ops,
                                    char *out, const char *in, char *scratch,
                                    size_t size, size_t elem_size, uint64_t center) {
    return nshuf_decode_impl(ops, out, in, scratch, size, elem_size, 1, center);
}

int neoshuf_encode_block(char *out, const char *in, char *scratch,
                         size_t size, size_t elem_size) {
    return nshuf_encode_with_ops(nshuf_get_ops(), out, in, scratch, size, elem_size);
}

int neoshuf_decode_block(char *out, const char *in, char *scratch,
                         size_t size, size_t elem_size) {
    return nshuf_decode_with_ops(nshuf_get_ops(), out, in, scratch, size, elem_size);
}

int neoshuf_encode_block_zz(char *out, const char *in, char *scratch,
                            size_t size, size_t elem_size, uint64_t center) {
    return nshuf_encode_zz_with_ops(nshuf_get_ops(), out, in, scratch, size, elem_size, center);
}

int neoshuf_decode_block_zz(char *out, const char *in, char *scratch,
                            size_t size, size_t elem_size, uint64_t center) {
    return nshuf_decode_zz_with_ops(nshuf_get_ops(), out, in, scratch, size, elem_size, center);
}

const char *neoshuf_backend_name(void) {
    return nshuf_get_ops()->name;
}

int neoshuf_tier_count(void) {
    return NSHUF_NUM_TIERS;
}

const char *neoshuf_tier_name(int tier) {
    if (tier < 0 || tier >= NSHUF_NUM_TIERS)
        return NULL;
    return nshuf_tiers[tier]->name;
}

int neoshuf_tier_supported(int tier) {
    if (tier < 0 || tier >= NSHUF_NUM_TIERS)
        return 0;
    return nshuf_check_tier_supported(nshuf_tiers[tier]);
}

int neoshuf_encode_block_tier(int tier, char *out, const char *in, char *scratch,
                              size_t size, size_t elem_size) {
    if (tier < 0 || tier >= NSHUF_NUM_TIERS)
        return -1;
    return nshuf_encode_with_ops(nshuf_tiers[tier], out, in, scratch, size, elem_size);
}

int neoshuf_decode_block_tier(int tier, char *out, const char *in, char *scratch,
                              size_t size, size_t elem_size) {
    if (tier < 0 || tier >= NSHUF_NUM_TIERS)
        return -1;
    return nshuf_decode_with_ops(nshuf_tiers[tier], out, in, scratch, size, elem_size);
}

int neoshuf_encode_block_zz_tier(int tier, char *out, const char *in, char *scratch,
                                 size_t size, size_t elem_size, uint64_t center) {
    if (tier < 0 || tier >= NSHUF_NUM_TIERS)
        return -1;
    return nshuf_encode_zz_with_ops(nshuf_tiers[tier], out, in, scratch, size, elem_size, center);
}

int neoshuf_decode_block_zz_tier(int tier, char *out, const char *in, char *scratch,
                                 size_t size, size_t elem_size, uint64_t center) {
    if (tier < 0 || tier >= NSHUF_NUM_TIERS)
        return -1;
    return nshuf_decode_zz_with_ops(nshuf_tiers[tier], out, in, scratch, size, elem_size, center);
}

const char *neoshuf_version(void) {
    return NEOSHUF_VERSION;
}
