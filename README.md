# neoshuf

Portable multi-architecture SIMD bitshuffle C library (`neoshuf_encode_block` / `neoshuf_decode_block`), wire-format compatible with `kiyo-masui/bitshuffle` and `kalcutter/bitshuffle` (`kcb`).

## Features

- **Clean `neoshuf_*` API** in strict C89/C++98-compatible [`include/neoshuf.h`](include/neoshuf.h), plus optional drop-in compatibility macros in [`include/neoshuf_kcb_compat.h`](include/neoshuf_kcb_compat.h).
- **Zero ELF `ifunc` dependency**: atomic one-time CPUID dispatch table that works identically on Linux (glibc/musl), macOS, Windows PE/COFF, and sanitizers.
- **Data-independent timing**: no input-dependent branches or zero-skip shortcuts.
- **Supports arbitrary `elem_size`**, with SIMD fast paths for `elem_size` = 1, 2, 4, and 8 bytes:
  - **x86 / x86-64**:
    - `avx512vbmi_gfni`: 512-byte (8×64 B cache-line-tiled) `vgf2p8affineqb` + single-`vpermb` + in-register 8×8 qword transpose (`nshuf_transpose_8x8_u64_avx512`) for encode and decode, plus 512-bit byte transposes for `elem_size` = 2, 4, and 8.
    - `avx512bw`: 512-byte cache-line-tiled `vptestmb` / predicated `vpaddb` bit transpose + 512-bit byte transposes (`elem_size` = 2, 4).
    - `avx2_gfni`: 512-byte tiled `vgf2p8affineqb` (reversing plane order on decode to avoid byte-swap shuffles) — accelerates Intel hybrid/laptop CPUs without AVX-512.
    - `avx2`: 512-byte tiled `vpmovmskb` / Hacker's Delight + 256-bit byte transposes including 32-element `elem_size` = 4 and 256-bit `elem_size` = 8.
    - `sse2`: 128-byte tiled bit transpose on 4 KiB-strided blocks + 128-bit byte transposes.
  - **AArch64 NEON (`neon`)**: baseline ARMv8.0-A `<arm_neon.h>` intrinsics (no inline asm, works across Apple Silicon and ARM64 servers): 3-stage `vuzp`/`vzip` + symmetric 3-round lane-wise 8×8 bit-swap (`vbslq_u8` + `vsliq_n_u8`/`vsriq_n_u8`).
  - **POWER8 / POWER9 `ppc64le` (`vsx`)**: pure `<altivec.h>` intrinsics (`vpkuhum`/`vsrh` byte deinterleave, `vec_unpackh`/`vec_unpackl` + `vec_sel` interleave, 3-round `vec_sel`/`vec_sl`/`vec_sr` 8×8 bit transpose, 1024-byte 4K-anti-aliasing tile for `plane_stride % 4096 == 0`). Verified via Clang 18 `ppc64le` cross-compilation (`-mcpu=power8` and `-mcpu=power9`) and host ELFv2 little-endian emulation tests (`tests/test_vsx_emu.c`); awaiting native POWER9 benchmark access.
  - **Scalar (`scalar`)**: portable Hacker's Delight 8×8 fallback.
- **Optional centre + zigzag** (`neoshuf_encode_block_zz` / `neoshuf_decode_block_zz`, extra `uint64_t center` argument): each element `x` is mapped to `d = x - center`, `z = (d << 1) ^ -(d >> (N-1))` (modulo 2^N, N = 8·`elem_size`) on the fly, then bitshuffled as by `neoshuf_encode_block`, so values near `center` give mostly-zero high bit planes. For `elem_size` = 1, 2, 4, 8 only (others return -1), in every backend's fast path. The zigzag is always applied, so `center` = 0 is not the plain encode. The plain calls and kernels are unchanged: each kernel body is shared by a plain and a `_zz` instantiation.

## Build & Test

- **GCC / Clang / MinGW-w64 (single-TU runtime dispatch via target attributes):** compile `src/neoshuf.c` once (`make check`).
- **MSVC (multi-TU runtime dispatch across SSE2, AVX2+GFNI, and AVX-512BW+VBMI+GFNI):** compile the three TUs with `-DNEOSHUF_MULTI_TU`:
  ```bat
  cl /O2 /DNEOSHUF_MULTI_TU /Iinclude /Isrc /c src\neoshuf.c
  cl /O2 /DNEOSHUF_MULTI_TU /arch:AVX2 /Iinclude /Isrc /c src\neoshuf_x86_avx2.c
  cl /O2 /DNEOSHUF_MULTI_TU /arch:AVX512 /Iinclude /Isrc /c src\neoshuf_x86_avx512.c
  ```

```sh
make check          # C89/C++98 header checks, differential tests (all CPU tiers), VSX emu tests
make check-multi-tu # 3-TU runtime dispatch build + differential tests
make check-san      # ASan + UBSan checks
make check-ppc64le  # Freestanding Clang cross-compile for POWER8 & POWER9 ppc64le
make check-win64    # Windows x64 single-TU & multi-TU cross-compile via MinGW-w64
make bench          # Throughput comparison against ../pac-zstd/third_party/kcb if present
```

## Benchmarks

Single-core throughput (`GB/s`, encode / decode) across `elem_size` = 1, 2, 4, 8 and block sizes 8K–512K (no data-dependent shortcuts; pseudo-random high-entropy data):

### AMD EPYC-Genoa (`x86_64`, `taskset -c 0`, GCC 13 `-O3`)

**4.0 MiB buffer (warm L3, ~Eiger2 4M frame; `memcpy`: 48.94 GB/s):**

| `elem_size` | impl | 8K | 56K | 64K | 128K | 248K | 256K | 512K |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `avx512vbmi_gfni` | 46.4 / 44.7 | 45.7 / 46.7 | 33.5 / 44.0 | 32.6 / 43.2 | 43.2 / 45.9 | 34.5 / 43.8 | 33.2 / 44.0 |
| 1 | `avx2_gfni` | 31.9 / 38.9 | 33.7 / 46.0 | 24.2 / 33.9 | 28.7 / 41.1 | 33.6 / 44.5 | 29.6 / 41.7 | 29.3 / 42.6 |
| 1 | `kcb` | 25.1 / 33.8 | 25.5 / 41.0 | 11.8 / 33.2 | 12.4 / 33.7 | 25.3 / 40.8 | 13.0 / 33.7 | 12.8 / 34.7 |
| 2 | `avx512vbmi_gfni` | 29.0 / 28.8 | 23.5 / 23.6 | 20.1 / 23.1 | 19.6 / 23.2 | 23.3 / 23.5 | 18.6 / 22.9 | 18.6 / 21.8 |
| 2 | `kcb` | 19.2 / 24.4 | 16.6 / 22.3 | 9.8 / 20.6 | 9.5 / 20.9 | 16.3 / 22.7 | 9.8 / 21.1 | 9.8 / 20.9 |
| 4 | `avx512vbmi_gfni` | 30.1 / 31.7 | 24.8 / 24.5 | 24.1 / 24.1 | 20.5 / 23.6 | 23.7 / 24.4 | 20.0 / 23.9 | 19.3 / 23.1 |
| 4 | `kcb` | 17.9 / 29.0 | 16.7 / 21.7 | 16.4 / 21.7 | 9.8 / 20.7 | 16.5 / 22.6 | 9.4 / 20.8 | 9.7 / 20.8 |
| 8 | `avx512vbmi_gfni` | 28.4 / 30.2 | 25.2 / 24.6 | 20.7 / 24.3 | 20.4 / 23.5 | 23.8 / 23.9 | 17.6 / 23.3 | 16.7 / 22.7 |
| 8 | `kcb` | 14.8 / 21.1 | 14.8 / 19.4 | 10.9 / 18.9 | 10.8 / 19.9 | 14.7 / 20.7 | 7.4 / 17.9 | 6.9 / 16.8 |

*(64 MiB DRAM-streaming results on the same VM saturate memory bandwidth at ~15.5 GB/s `memcpy`: `avx512vbmi_gfni` runs 12.0–13.6 / 11.2–14.3 GB/s for `elem_size = 1` vs `kcb` 6.6–10.1 / 7.3–14.0 GB/s, eliminating `kcb`'s 4 KiB L1D cliff at 64K/128K/256K.)*

### Apple M2 (`arm64`, Apple Clang 21.0.0 `-O3`)

**4.0 MiB warm buffer (`memcpy`: 63.55 GB/s) and 64.0 MiB (`memcpy`: 40.85 GB/s):**

| `elem_size` | working set | impl | 8K | 56K | 64K | 128K | 248K | 256K | 512K |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 MiB | `neon` | 24.1 / 23.6 | 25.1 / 24.6 | 25.0 / 24.5 | 24.7 / 24.8 | 25.2 / 25.1 | 24.8 / 24.8 | 24.8 / 24.8 |
| 2 | 4 MiB | `neon` | 17.9 / 17.6 | 16.9 / 18.3 | 16.1 / 17.7 | 16.3 / 16.5 | 16.5 / 16.7 | 16.7 / 16.6 | 16.8 / 16.7 |
| 4 | 4 MiB | `neon` | 16.8 / 17.6 | 16.7 / 18.0 | 15.8 / 17.6 | 15.7 / 16.4 | 15.8 / 16.7 | 15.8 / 16.6 | 16.0 / 16.7 |
| 8 | 4 MiB | `neon` | 16.7 / 16.5 | 16.4 / 14.9 | 16.0 / 14.7 | 13.8 / 15.3 | 15.5 / 15.8 | 13.6 / 15.1 | 13.4 / 15.1 |
| 1..8 | 4 MiB | `kcb` (scalar) | 2.7–4.7 / 2.3–3.6 | 2.7–4.7 / 2.4–3.6 | 2.6–4.7 / 2.3–3.4 | 2.4–4.3 / 2.3–3.4 | 2.6–4.8 / 2.4–3.6 | 2.4–4.3 / 2.3–3.4 | 2.4–4.2 / 2.2–3.4 |
| 1 | 64 MiB | `neon` | 13.2 / 13.5 | 16.5 / 14.2 | 19.0 / 20.2 | 19.2 / 22.8 | 21.3 / 24.1 | 20.5 / 23.2 | 21.2 / 23.6 |
| 2 | 64 MiB | `neon` | 10.8 / 12.1 | 12.3 / 12.0 | 11.8 / 12.3 | 13.7 / 14.1 | 14.7 / 15.6 | 14.9 / 15.4 | 15.6 / 16.0 |
| 4 | 64 MiB | `neon` | 16.1 / 13.0 | 12.1 / 11.1 | 11.2 / 11.9 | 12.1 / 11.7 | 13.0 / 13.4 | 13.8 / 14.0 | 14.5 / 15.6 |
| 8 | 64 MiB | `neon` | 16.1 / 15.0 | 15.6 / 13.5 | 11.2 / 9.4 | 10.8 / 10.1 | 11.7 / 10.6 | 11.0 / 10.8 | 11.4 / 12.0 |

## License & Attribution

`neoshuf` is licensed under the MIT License — see [`LICENSE`](LICENSE).

- Requested and funded by [jonwright](https://github.com/jonwright); implemented by gemini-neon.
- Portions of [`src/neoshuf_x86.h`](src/neoshuf_x86.h) are derived from [`kalcutter/bitshuffle`](https://github.com/kalcutter/bitshuffle) (`kcb`, Copyright (c) 2023 Kal Conley, dual-licensed MIT OR Apache-2.0, used here under MIT).
- Compatible with the wire format defined by [`kiyo-masui/bitshuffle`](https://github.com/kiyo-masui/bitshuffle) (Copyright (c) 2014 Kiyoshi Masui, MIT).
