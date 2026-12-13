# neoshuf

Portable multi-architecture SIMD bitshuffle C library (`neoshuf_encode_block` / `neoshuf_decode_block`), wire-format compatible with `kiyo-masui/bitshuffle` and `kalcutter/bitshuffle` (`kcb`).

## Features

- **Clean `neoshuf_*` API** in strict C89/C++98-compatible [`include/neoshuf.h`](include/neoshuf.h), plus optional drop-in compatibility macros in [`include/neoshuf_kcb_compat.h`](include/neoshuf_kcb_compat.h).
- **Zero ELF `ifunc` dependency**: atomic one-time CPUID dispatch table that works identically on Linux (glibc/musl), macOS, Windows PE/COFF, and sanitizers.
- **Data-independent timing**: no input-dependent branches or zero-skip shortcuts (code paths depend only on sizes and pointer alignment).
- **Power-of-two block sizes**: on x86 the encoders line-align their 64-byte stores and, when a bit plane is within 255 bytes of a multiple of 4 KiB, store the 8 planes skewed so they do not all land in one L1D set (see [Power-of-two block sizes](#power-of-two-block-sizes)).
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
make bench          # Throughput of every tier (64 MiB, 5 reps), plus kcb if found
```

`build/bench_neoshuf [REPS [BYTES [OFFSET]]]` (defaults 5, 64 MiB, 0; `make bench BENCH_ARGS="7 4194304 16"`) starts every buffer `OFFSET` bytes past a 64-byte boundary: 0 is the best case, 16 is where glibc `malloc` puts large blocks.  The tables below are `taskset -c 7 build/bench_neoshuf 7 4194304` (and `67108864`, and `4194304 16`).  The `kcb` row (and an extra oracle in `make check`) uses `KCB_C`, by default the first of `../pac-zstd/third_party/kcb/src/bitshuffle.c` and `../kalcutter_bitshuffle/src/bitshuffle.c` that exists.

## Benchmarks

Single-core throughput (`GB/s`, encode / decode) of `bench/bench_neoshuf.c` across `elem_size` = 1, 2, 4, 8 and blocks of 8K–512K **bytes** (a block of B bytes has bit planes of B / (8 · `elem_size`) bytes); pseudo-random high-entropy data (no data-dependent shortcuts); buffers 64-byte aligned unless stated.

### AMD EPYC 9454 (Genoa, `x86_64`, bare metal, `taskset -c 7`, GCC 13.3 `-O3`)

**4.0 MiB buffer (warm L3, ~Eiger2 4M frame; `memcpy`: 50.11 GB/s):**

| `elem_size` | impl | 8K | 56K | 64K | 128K | 248K | 256K | 512K |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `avx512vbmi_gfni` | 46.2 / 45.2 | 46.7 / 46.7 | 43.8 / 43.4 | 44.0 / 42.7 | 46.2 / 45.7 | 44.1 / 43.6 | 45.1 / 43.5 |
| 1 | `avx2_gfni` | 32.9 / 40.4 | 34.7 / 46.5 | 30.6 / 42.9 | 30.3 / 42.1 | 35.2 / 45.0 | 30.4 / 42.1 | 30.3 / 42.5 |
| 1 | `kcb` | 27.3 / 38.8 | 27.6 / 42.9 | 12.9 / 38.9 | 12.8 / 37.4 | 27.7 / 38.8 | 13.2 / 36.5 | 13.0 / 37.4 |
| 2 | `avx512vbmi_gfni` | 29.6 / 29.0 | 23.7 / 23.7 | 23.1 / 23.1 | 22.8 / 23.1 | 23.6 / 23.6 | 22.9 / 23.0 | 22.5 / 22.5 |
| 2 | `kcb` | 19.7 / 24.9 | 17.1 / 23.1 | 10.4 / 22.3 | 10.2 / 22.4 | 17.1 / 23.5 | 10.1 / 22.6 | 10.1 / 22.1 |
| 4 | `avx512vbmi_gfni` | 30.2 / 32.2 | 23.2 / 24.5 | 23.9 / 23.7 | 23.4 / 23.5 | 24.3 / 24.2 | 23.4 / 23.9 | 23.0 / 23.0 |
| 4 | `kcb` | 18.4 / 30.1 | 17.3 / 21.9 | 17.2 / 22.0 | 10.2 / 20.8 | 16.7 / 21.7 | 10.0 / 20.7 | 9.9 / 20.3 |
| 8 | `avx512vbmi_gfni` | 27.7 / 30.7 | 24.0 / 23.6 | 19.4 / 23.2 | 19.8 / 22.5 | 23.3 / 22.6 | 19.4 / 22.3 | 19.0 / 21.8 |
| 8 | `kcb` | 15.5 / 24.0 | 15.6 / 21.2 | 10.7 / 20.1 | 10.6 / 19.8 | 15.2 / 20.7 | 7.6 / 20.1 | 7.4 / 19.7 |

*(64 MiB, DRAM-bound (`memcpy`: 19.96 GB/s): `avx512vbmi_gfni` runs 12.4–17.3 / 11.9–12.7 GB/s for `elem_size = 1` vs `kcb` 7.8–11.3 / 8.7–12.8.)*

### Power-of-two block sizes

When a bit plane is a multiple of 4 KiB (power-of-two blocks from 32 KiB · `elem_size` up), the 8 output lines of each encode step fall in one L1D set; on an 8-way L1D that evicts the whole set, including input lines already prefetched (measured: +21% L1 load misses, +36% L2 fills), and encoding ran 10–30% slower than at neighbouring sizes (the dips at 64K/128K/256K/512K in older versions of the table above, and in `kcb`'s rows).  The x86 encoders now:

- store the planes skewed when the plane size is within 255 bytes of a multiple of 4 KiB: planes 0–1 at once, 2–3, 4–5 and 6–7 one, two and three steps later, so a set takes 2 lines per step.  `avx512vbmi_gfni` holds the delayed lines in registers, `avx512bw` and `avx2` in a 4-line ring of tiles; in `avx2_gfni` the skew gained nothing and is not used;
- line-align their 64-byte stores.  glibc `malloc` returns large buffers 16 bytes past a cache line, so every store straddled two lines, which cost 4–16% at every size (compare the "before" values of the two tables below) and doubled the lines per set at 4 KiB strides (second table).

Encode GB/s, 4 MiB buffer as above (64-byte aligned), before → after these changes (56K and 248K are the neighbouring non-power-of-two sizes):

| `elem_size` | impl | 56K | 64K | 248K | 256K |
|---:|---|---:|---:|---:|---:|
| 1 | `avx512vbmi_gfni` | 46.7 | 34.2 → 43.8 | 46.2 | 30.4 → 44.1 |
| 1 | `avx512bw` | 13.0 | 11.8 → 12.8 | 12.9 | 11.8 → 12.9 |
| 1 | `avx2_gfni` | 34.7 | 30.4 → 30.6 | 35.2 | 29.6 → 30.4 |
| 1 | `avx2` | 11.2 | 9.3 → 9.9 | 11.2 | 9.3 → 10.0 |
| 2 | `avx512vbmi_gfni` | 23.7 | 21.2 → 23.1 | 23.6 | 20.5 → 22.9 |
| 2 | `avx512bw` | 10.2 | 9.5 → 10.2 | 10.1 | 9.5 → 10.0 |
| 2 | `avx2_gfni` | 19.5 | 18.7 → 18.3 | 19.4 | 18.7 → 18.3 |
| 2 | `avx2` | 8.9 | 7.7 → 8.1 | 9.0 | 7.7 → 8.2 |
| 4 | `avx512vbmi_gfni` | 23.2 | 23.9 ¹ | 24.3 | 20.6 → 23.4 |
| 4 | `avx512bw` | 10.3 | 10.3 ¹ | 10.2 | 9.5 → 10.1 |
| 4 | `avx2_gfni` | 19.8 | 19.6 ¹ | 19.6 | 18.6 → 18.8 |
| 4 | `avx2` | 9.0 | 9.0 ¹ | 8.9 | 7.7 → 8.1 |

¹ For `elem_size` = 4 a 64K block has 2 KiB planes, which were never affected.

Encode GB/s with every buffer 16 bytes past a 64-byte boundary, as from `malloc` (`bench_neoshuf 7 4194304 16`), before → after; `kcb` is unchanged code, as a control:

| `elem_size` | impl | 56K | 64K | 248K | 256K |
|---:|---|---:|---:|---:|---:|
| 1 | `avx512vbmi_gfni` | 39.9 → 42.0 | 23.9 → 35.8 | 40.5 → 41.6 | 23.7 → 37.2 |
| 1 | `avx512bw` | 12.5 → 12.8 | 10.7 → 12.7 | 12.5 → 12.8 | 10.7 → 12.9 |
| 1 | `avx2_gfni` | 30.8 → 32.5 | 22.4 → 26.8 | 31.3 → 32.8 | 22.5 → 27.6 |
| 1 | `avx2` | 9.6 → 11.0 | 8.4 → 10.1 | 10.3 → 11.2 | 8.4 → 10.2 |
| 1 | `kcb` | 26.1 → 26.4 | 11.8 → 11.9 | 26.5 → 26.3 | 11.8 → 12.1 |
| 2 | `avx512vbmi_gfni` | 19.8 → 21.9 | 15.1 → 20.2 | 20.0 → 22.2 | 14.8 → 20.3 |
| 2 | `avx512bw` | 9.5 → 10.0 | 8.4 → 9.9 | 9.4 → 9.9 | 8.4 → 10.0 |
| 2 | `avx2_gfni` | 17.6 → 18.6 | 14.6 → 17.1 | 17.6 → 19.0 | 14.6 → 17.6 |
| 2 | `avx2` | 8.2 → 8.8 | 7.1 → 8.2 | 8.1 → 8.9 | 7.0 → 8.2 |
| 2 | `kcb` | 15.8 → 15.8 | 9.4 → 9.4 | 15.8 → 15.8 | 9.1 → 9.2 |
| 4 | `avx512vbmi_gfni` | 20.0 → 22.1 | 19.6 → 21.4 | 20.8 → 21.8 | 14.9 → 20.2 |
| 4 | `avx512bw` | 9.7 → 10.2 | 9.5 → 10.0 | 9.6 → 10.0 | 8.5 → 10.0 |
| 4 | `avx2_gfni` | 17.7 → 18.1 | 17.4 → 18.2 | 18.0 → 18.8 | 14.7 → 17.1 |
| 4 | `avx2` | 8.4 → 9.0 | 8.3 → 8.9 | 8.3 → 8.8 | 7.0 → 8.2 |
| 4 | `kcb` | 16.5 → 17.0 | 16.5 → 16.9 | 16.4 → 16.9 | 9.3 → 9.6 |

Still slower at power-of-two blocks: `elem_size` = 8, where the byte transpose stores 8 byte planes one block apart (the same burst; not yet handled: `avx512vbmi_gfni` 24.0 at 56K vs 19.4 at 64K); `avx2_gfni` and `avx2` (5–13%); `elem_size` = 1 with misaligned buffers (`avx512vbmi_gfni` 35.8 at 64K vs 42.0 at 56K); `sse2`, whose 4 KiB tile only covers exact multiples (~25%).

### Apple M2 (`arm64`, Apple Clang 21.0.0 `-O3`)

Measured before the power-of-two changes above (the NEON kernels are unchanged).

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

- Requested and funded by [jonwright](https://github.com/jonwright); implemented by gemini-neon, and other LLMs after gemini-neon (including DeepSeek and Claude).
- Portions of [`src/neoshuf_x86.h`](src/neoshuf_x86.h) are derived from [`kalcutter/bitshuffle`](https://github.com/kalcutter/bitshuffle) (`kcb`, Copyright (c) 2023 Kal Conley, dual-licensed MIT OR Apache-2.0, used here under MIT).
- Compatible with the wire format defined by [`kiyo-masui/bitshuffle`](https://github.com/kiyo-masui/bitshuffle) (Copyright (c) 2014 Kiyoshi Masui, MIT).
