# neoshuf

Portable multi-architecture SIMD bitshuffle C library (`neoshuf_encode_block` / `neoshuf_decode_block`), wire-format compatible with `kiyo-masui/bitshuffle` and `kalcutter/bitshuffle` (`kcb`).

## Features

- **Clean `neoshuf_*` API** in strict C89/C++98-compatible [`include/neoshuf.h`](include/neoshuf.h), plus optional drop-in compatibility macros in [`include/neoshuf_kcb_compat.h`](include/neoshuf_kcb_compat.h).
- **Zero ELF `ifunc` dependency**: atomic one-time CPUID dispatch table that works identically on Linux (glibc/musl), macOS, Windows PE/COFF, and sanitizers.
- **Data-independent timing**: no input-dependent branches or zero-skip shortcuts (code paths depend only on sizes and pointer alignment).
- **Power-of-two block sizes**: on x86 the encoders line-align their 64-byte stores and, when a bit plane is within 255 bytes of a multiple of 4 KiB, store the 8 planes skewed so they do not all land in one L1D set, in the bit transpose and in the `elem_size` = 8 byte transpose (see [Power-of-two block sizes](#power-of-two-block-sizes)).
- **Supports arbitrary `elem_size`**, with SIMD fast paths for `elem_size` = 1, 2, 4, and 8 bytes:
  - **x86 / x86-64**:
    - `avx512vbmi_gfni`: 512-byte (8×64 B cache-line-tiled) `vgf2p8affineqb` + single-`vpermb` + in-register 8×8 qword transpose (`nshuf_transpose_8x8_u64_avx512`) for encode and decode, plus 512-bit byte transposes for `elem_size` = 2, 4, and 8.
    - `avx512bw`: 512-byte encode bit transpose in vector registers (`vpunpck*` 8×8 word transpose, 3 rounds of `vpternlogq` bit swaps, `vpermw`), cache-line-tiled predicated `vpaddb` decode, + 512-bit byte transposes (`elem_size` = 2, 4).
    - `avx2_gfni`: 512-byte tiled `vgf2p8affineqb` (reversing plane order on decode to avoid byte-swap shuffles) — accelerates Intel hybrid/laptop CPUs without AVX-512.
    - `avx2`: 512-byte tiled `vpmovmskb` / Hacker's Delight + 256-bit byte transposes including 32-element `elem_size` = 4 and 256-bit `elem_size` = 8.
    - `sse2`: 128-byte encode bit transpose in registers (`punpck*` shuffles, 3 rounds of shift/XOR bit swaps; 32-bit builds: `pmovmskb`, through a skewed 4-line ring near 4 KiB strides) + 128-bit byte transposes.
  - **AArch64 NEON (`neon`)**: baseline ARMv8.0-A `<arm_neon.h>` intrinsics (no inline asm, works across Apple Silicon and ARM64 servers): 3-stage `vuzp`/`vzip` + symmetric 3-round lane-wise 8×8 bit-swap (`vbslq_u8` + `vsliq_n_u8`/`vsriq_n_u8`).
  - **POWER8 / POWER9 `ppc64le` (`vsx`)**: pure `<altivec.h>` intrinsics (`vpkuhum`/`vsrh` byte deinterleave, `vec_unpackh`/`vec_unpackl` + `vec_sel` interleave, 3-round `vec_sel`/`vec_sl`/`vec_sr` 8×8 bit transpose). Tested natively on POWER9 (GCC 9.4 and Clang 10, `-mcpu=power8` and `-mcpu=power9`, and ASan + UBSan), by Clang 18 `ppc64le` cross-compilation and by host emulation tests (`tests/test_vsx_emu.c`).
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
make check-tag TAG=v0.0.2  # Does a release tag match the version in the header? (CI runs it on tags)
make bench          # Throughput of every tier (64 MiB, 5 reps), plus kcb if found
```

`build/bench_neoshuf [REPS [BYTES [OFFSET]]]` (defaults 5, 64 MiB, 0; `make bench BENCH_ARGS="7 4194304 16"`) starts every buffer `OFFSET` bytes past a 64-byte boundary: 0 is the best case, 16 is where glibc `malloc` puts large blocks.  The x86 and POWER9 tables below are `build/bench_neoshuf 7 4194304` (and `5 67108864`, and `7 4194304 16`) pinned to one core with `taskset`.  The `kcb` row (and an extra oracle in `make check`) uses `KCB_C`, by default the first of `../pac-zstd/third_party/kcb/src/bitshuffle.c` and `../kalcutter_bitshuffle/src/bitshuffle.c` that exists.

### Version

`include/neoshuf.h` holds the version, so a vendored copy says which release it came from: `NEOSHUF_VERSION` (`"0.0.2"`) and `NEOSHUF_VERSION_NUMBER` (10000 · major + 100 · minor + patch, for `#if`).  `neoshuf_version()` returns the version the library was compiled as.  For a release, edit the three numbers there, then tag that commit `vMAJOR.MINOR.PATCH`.

## Benchmarks

Single-core throughput (`GB/s`, encode / decode) of `bench/bench_neoshuf.c` across `elem_size` = 1, 2, 4, 8 and blocks of 8K–512K **bytes** (a block of B bytes has bit planes of B / (8 · `elem_size`) bytes); pseudo-random high-entropy data (no data-dependent shortcuts); buffers 64-byte aligned unless stated.  The x86 and POWER9 numbers were measured on otherwise idle machines in December 2026; each is the median of several runs (4 or 5 for 4 MiB buffers, 2 for 64 MiB), with the versions being compared run alternately.  Runs typically agreed to about 1%.

### AMD EPYC 9454 (Genoa, Zen 4, `x86_64`, GCC 13.3 `-O3`)

**4.0 MiB buffer (warm L3, ~Eiger2 4M frame; `memcpy`: 50.1 GB/s):**

| `elem_size` | impl | 8K | 56K | 64K | 128K | 248K | 256K | 512K |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `avx512vbmi_gfni` | 46.3 / 46.4 | 46.6 / 47.3 | 44.1 / 43.9 | 43.5 / 42.7 | 46.2 / 45.8 | 44.3 / 43.2 | 45.1 / 43.4 |
| 1 | `avx2_gfni` | 32.6 / 40.0 | 34.4 / 46.9 | 30.1 / 42.9 | 29.9 / 41.4 | 34.9 / 45.7 | 30.0 / 42.7 | 29.9 / 43.4 |
| 1 | `kcb` | 27.4 / 39.2 | 27.6 / 43.0 | 12.9 / 39.5 | 12.9 / 38.6 | 27.6 / 41.9 | 13.2 / 39.9 | 13.2 / 40.7 |
| 2 | `avx512vbmi_gfni` | 30.5 / 30.2 | 24.0 / 28.9 | 23.6 / 28.8 | 23.4 / 29.0 | 24.2 / 29.2 | 23.1 / 29.2 | 23.3 / 29.2 |
| 2 | `avx2_gfni` | 21.9 / 26.8 | 19.7 / 23.4 | 18.6 / 23.2 | 18.7 / 23.3 | 19.7 / 23.5 | 18.6 / 23.2 | 18.2 / 22.9 |
| 2 | `kcb` | 19.7 / 25.7 | 17.1 / 22.9 | 10.4 / 22.3 | 10.2 / 22.3 | 17.1 / 23.4 | 10.1 / 22.5 | 10.0 / 22.1 |
| 4 | `avx512vbmi_gfni` | 30.1 / 33.1 | 23.6 / 28.1 | 23.9 / 28.4 | 23.4 / 28.2 | 24.1 / 28.3 | 23.3 / 28.2 | 23.0 / 28.3 |
| 4 | `avx2_gfni` | 22.7 / 26.5 | 19.9 / 22.3 | 19.6 / 22.3 | 18.6 / 22.3 | 19.5 / 22.5 | 18.5 / 22.2 | 18.2 / 22.3 |
| 4 | `kcb` | 18.5 / 30.4 | 17.4 / 22.1 | 17.3 / 22.1 | 10.3 / 21.4 | 17.2 / 22.2 | 10.2 / 21.5 | 10.1 / 20.8 |
| 8 | `avx512vbmi_gfni` | 28.8 / 32.6 | 24.0 / 26.9 | 23.8 / 26.9 | 23.4 / 28.0 | 23.8 / 26.9 | 22.8 / 27.0 | 22.5 / 27.3 |
| 8 | `avx2_gfni` | 19.1 / 29.4 | 18.7 / 22.0 | 15.8 / 21.8 | 15.9 / 21.9 | 18.8 / 22.2 | 15.3 / 22.0 | 15.0 / 21.7 |
| 8 | `kcb` | 15.5 / 24.4 | 15.6 / 21.2 | 10.8 / 20.3 | 10.8 / 20.4 | 15.4 / 21.4 | 7.6 / 20.1 | 7.4 / 19.7 |

*(64 MiB, DRAM-bound (`memcpy`: 20.2 GB/s): `avx512vbmi_gfni` runs 11.7–16.6 / 11.4–12.5 GB/s for `elem_size = 1` vs `kcb` 7.7–11.0 / 8.4–12.3.)*

### Power-of-two block sizes

When a bit plane is a multiple of 4 KiB (power-of-two blocks from 32 KiB · `elem_size` up), the 8 output lines of each encode step fall in one L1D set; on an 8-way L1D that evicts the whole set, including input lines already prefetched (measured: +21% L1 load misses, +36% L2 fills), and encoding ran 10–30% slower than at neighbouring sizes (the dips at 64K/128K/256K/512K in older versions of the table above, and in `kcb`'s rows).  The x86 encoders now:

- store the planes skewed when the plane size is within 255 bytes of a multiple of 4 KiB: planes 0–1 at once, 2–3, 4–5 and 6–7 one, two and three steps later, so a set takes 2 lines per step.  `avx512vbmi_gfni` holds the delayed lines in registers (64-bit builds only), `avx512bw` and `avx2` (and `sse2` in 32-bit builds) in a 4-line ring of tiles; in `avx2_gfni` the skew gained nothing in the bit transpose and is not used there;
- do the same in the `elem_size` = 8 byte transpose, which stores 8 byte planes one block apart (every x86 SIMD tier except `sse2`; `avx2_gfni` and `avx512bw` share the `avx2` kernel);
- line-align their 64-byte stores.  glibc `malloc` returns large buffers 16 bytes past a cache line, so every store straddled two lines, which cost every tier but `sse2` 1–17% at 56K and 248K (compare the "before" values of the two tables below) and doubled the lines per set at 4 KiB strides (second table).

Encode GB/s, 4 MiB buffer as above (64-byte aligned), before (5160b92) → after these changes (a4933b5; `avx512bw` and `sse2`: with their later in-register encoders) (56K and 248K are the neighbouring non-power-of-two sizes):

| `elem_size` | impl | 56K | 64K | 248K | 256K |
|---:|---|---:|---:|---:|---:|
| 1 | `avx512vbmi_gfni` | 46.2 → 46.6 | 34.5 → 44.1 | 44.6 → 46.2 | 34.1 → 44.3 |
| 1 | `avx512bw` | 13.0 → 28.6 | 11.8 → 24.6 | 13.0 → 28.6 | 11.8 → 24.8 |
| 1 | `avx2_gfni` | 34.8 → 34.4 | 30.2 → 30.1 | 34.8 → 34.9 | 30.2 → 30.0 |
| 1 | `avx2` | 11.2 → 11.3 | 9.4 → 10.0 | 11.3 → 11.3 | 9.3 → 10.0 |
| 1 | `sse2` | 6.8 → 13.4 | 5.2 → 12.7 | 6.1 → 13.4 | 5.2 → 12.6 |
| 2 | `avx512vbmi_gfni` | 24.3 → 24.0 | 21.3 → 23.6 | 24.4 → 24.2 | 20.4 → 23.1 |
| 2 | `avx512bw` | 10.3 → 18.1 | 9.6 → 16.8 | 10.2 → 17.9 | 9.5 → 16.7 |
| 2 | `avx2_gfni` | 19.8 → 19.7 | 18.7 → 18.6 | 19.8 → 19.7 | 18.7 → 18.6 |
| 2 | `avx2` | 9.0 → 9.0 | 7.8 → 8.2 | 9.0 → 9.0 | 7.8 → 8.2 |
| 2 | `sse2` | 5.9 → 10.0 | 4.6 → 9.5 | 5.5 → 10.1 | 4.6 → 9.6 |
| 4 | `avx512vbmi_gfni` | 24.1 → 23.6 | 24.2 → 23.9 | 24.3 → 24.1 | 20.6 → 23.3 |
| 4 | `avx512bw` | 10.3 → 18.2 | 10.3 → 18.1 | 10.2 → 17.9 | 9.5 → 16.6 |
| 4 | `avx2_gfni` | 19.9 → 19.9 | 19.8 → 19.6 | 19.6 → 19.5 | 18.6 → 18.5 |
| 4 | `avx2` | 9.1 → 9.1 | 9.0 → 9.1 | 8.9 → 8.9 | 7.8 → 8.2 |
| 4 | `sse2` | 5.8 → 9.4 | 5.8 → 9.4 | 5.5 → 9.4 | 4.4 → 9.0 |
| 8 | `avx512vbmi_gfni` | 24.3 → 24.0 | 20.2 → 23.8 | 23.9 → 23.8 | 18.0 → 22.8 |
| 8 | `avx512bw` | 10.0 → 17.0 | 8.3 → 14.6 | 9.9 → 16.1 | 7.8 → 13.7 |
| 8 | `avx2_gfni` | 18.9 → 18.7 | 13.8 → 15.8 | 19.0 → 18.8 | 13.2 → 15.3 |
| 8 | `avx2` | 8.9 → 8.9 | 7.5 → 8.2 | 8.8 → 8.5 | 6.6 → 7.5 |
| 8 | `sse2` | 6.0 → 9.8 | 5.2 → 7.7 | 5.8 → 9.7 | 4.0 → 7.4 |

For `elem_size` = 4 a 64K block has 2 KiB bit planes, which were never affected.  For `elem_size` = 8 its bit planes are 1 KiB, but its byte planes are 8 KiB, so the byte transpose is affected.

Encode GB/s with every buffer 16 bytes past a 64-byte boundary, as from `malloc` (`bench_neoshuf 7 4194304 16`), before → after; `kcb` is unchanged code, as a control:

| `elem_size` | impl | 56K | 64K | 248K | 256K |
|---:|---|---:|---:|---:|---:|
| 1 | `avx512vbmi_gfni` | 41.1 → 43.6 | 24.1 → 37.3 | 40.4 → 43.9 | 24.2 → 39.1 |
| 1 | `avx512bw` | 12.8 → 28.2 | 11.0 → 23.5 | 12.8 → 28.4 | 11.0 → 24.0 |
| 1 | `avx2_gfni` | 32.1 → 33.6 | 23.1 → 28.0 | 32.3 → 34.0 | 23.3 → 28.8 |
| 1 | `avx2` | 10.5 → 11.2 | 8.6 → 9.9 | 10.5 → 11.2 | 8.6 → 10.0 |
| 1 | `sse2` | 6.8 → 13.4 | 5.2 → 12.7 | 6.1 → 13.4 | 5.2 → 12.7 |
| 1 | `kcb` | 27.5 → 27.6 | 12.1 → 12.1 | 27.4 → 27.5 | 12.4 → 12.4 |
| 2 | `avx512vbmi_gfni` | 20.3 → 22.7 | 15.3 → 20.7 | 20.7 → 22.9 | 15.2 → 21.0 |
| 2 | `avx512bw` | 9.7 → 17.4 | 8.6 → 15.7 | 9.7 → 17.4 | 8.6 → 15.9 |
| 2 | `avx2_gfni` | 18.0 → 19.2 | 15.0 → 17.6 | 18.1 → 19.6 | 14.9 → 18.2 |
| 2 | `avx2` | 8.2 → 9.0 | 7.1 → 8.1 | 8.3 → 9.0 | 7.1 → 8.2 |
| 2 | `sse2` | 5.9 → 10.1 | 4.6 → 9.5 | 5.5 → 10.1 | 4.6 → 9.7 |
| 2 | `kcb` | 16.2 → 16.2 | 9.5 → 9.6 | 16.3 → 16.2 | 9.3 → 9.3 |
| 4 | `avx512vbmi_gfni` | 20.3 → 22.3 | 20.1 → 21.9 | 21.3 → 22.8 | 15.3 → 20.7 |
| 4 | `avx512bw` | 9.9 → 17.6 | 9.7 → 17.4 | 9.9 → 17.5 | 8.7 → 15.9 |
| 4 | `avx2_gfni` | 18.3 → 18.6 | 17.8 → 18.8 | 18.5 → 19.4 | 15.1 → 17.8 |
| 4 | `avx2` | 8.4 → 9.0 | 8.3 → 9.0 | 8.3 → 8.9 | 7.1 → 8.1 |
| 4 | `sse2` | 5.8 → 9.4 | 5.7 → 9.4 | 5.5 → 9.4 | 4.4 → 9.1 |
| 4 | `kcb` | 17.1 → 17.0 | 16.9 → 16.9 | 17.0 → 17.0 | 9.6 → 9.5 |
| 8 | `avx512vbmi_gfni` | 21.2 → 22.8 | 15.1 → 20.7 | 21.9 → 22.9 | 12.3 → 19.4 |
| 8 | `avx512bw` | 9.6 → 16.4 | 7.6 → 14.2 | 9.6 → 15.6 | 7.0 → 13.1 |
| 8 | `avx2_gfni` | 17.1 → 16.8 | 11.6 → 14.6 | 17.5 → 18.0 | 10.6 → 14.3 |
| 8 | `avx2` | 8.2 → 8.7 | 6.8 → 8.1 | 8.1 → 8.5 | 6.0 → 7.3 |
| 8 | `sse2` | 6.0 → 9.7 | 5.1 → 7.7 | 5.7 → 9.7 | 4.0 → 7.3 |
| 8 | `kcb` | 15.5 → 15.5 | 10.4 → 10.4 | 15.5 → 15.6 | 7.2 → 7.1 |

Still slower at power-of-two blocks than at their neighbours (64K vs 56K, 256K vs 248K), aligned buffers:

- `avx2_gfni`: 12–14% for `elem_size` = 1, about 5% for 2 and 4, 15–18% for 8;
- `avx2`: 8–12%;
- `avx512bw`: 7–15%;
- `sse2`: 4–6%, but 21–24% for `elem_size` = 8;
- `avx512vbmi_gfni`: at most 5%, but 8–15% with misaligned buffers.

The in-register `sse2` encoder is 1.5–2.3× as fast as the `pmovmskb` one it replaced (a4933b5) on Zen 4 and 1.1–1.4× on Cascade Lake (GCC, aligned buffers).  It has no special case for 4 KiB strides: the ring made it slower.

Decode in `avx512vbmi_gfni` for `elem_size` = 2, 4 and 8 goes through an aligned 16 KiB stack buffer when the block is larger than 16 KiB or the scratch buffer is misaligned.  From 56K up that made it 12–27% faster with aligned buffers and 3–27% with misaligned ones.

### Intel Xeon Gold 6248 (Cascade Lake, `x86_64`, GCC 13.3 and Clang 18.1 `-O3`)

No GFNI or VBMI, so `avx512bw` is the tier selected at run time.  **4.0 MiB buffer (`memcpy`: 12.7 GB/s):**

| `elem_size` | impl | 8K | 56K | 64K | 128K | 248K | 256K | 512K |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `avx512bw` (GCC) | 11.7 / 10.1 | 11.8 / 10.6 | 10.9 / 9.9 | 11.0 / 9.9 | 12.0 / 10.9 | 11.0 / 9.9 | 10.8 / 9.1 |
| 1 | `avx512bw` (Clang) | 12.2 / 12.1 | 12.2 / 12.1 | 11.8 / 11.9 | 11.8 / 11.9 | 12.3 / 12.2 | 11.8 / 11.9 | 11.7 / 11.8 |
| 1 | `avx2` (GCC) | 6.8 / 6.6 | 7.6 / 7.2 | 6.6 / 6.9 | 6.6 / 7.0 | 7.6 / 7.3 | 6.6 / 6.9 | 6.6 / 6.5 |
| 1 | `sse2` (GCC) | 6.3 / 3.9 | 6.2 / 3.9 | 6.1 / 3.9 | 6.1 / 3.9 | 6.2 / 3.9 | 6.1 / 3.9 | 6.0 / 3.9 |
| 1 | `kcb` (GCC) | 9.4 / 11.6 | 11.0 / 12.2 | 6.4 / 11.8 | 6.4 / 11.8 | 11.0 / 12.3 | 6.4 / 11.9 | 6.5 / 11.5 |
| 2 | `avx512bw` (GCC) | 10.3 / 7.7 | 9.4 / 7.7 | 8.5 / 7.2 | 8.5 / 7.3 | 9.6 / 7.9 | 8.5 / 7.3 | 7.4 / 6.6 |
| 2 | `avx512bw` (Clang) | 10.5 / 9.7 | 9.6 / 9.4 | 9.2 / 8.9 | 9.3 / 8.9 | 9.7 / 9.8 | 9.2 / 8.9 | 7.8 / 7.8 |
| 2 | `avx2` (GCC) | 5.9 / 5.3 | 5.5 / 5.5 | 5.0 / 5.4 | 5.1 / 5.4 | 5.6 / 5.5 | 5.0 / 5.3 | 4.7 / 5.0 |
| 2 | `sse2` (GCC) | 4.8 / 3.3 | 4.5 / 3.3 | 4.4 / 3.3 | 4.4 / 3.3 | 4.5 / 3.4 | 4.4 / 3.3 | 4.3 / 3.2 |
| 2 | `kcb` (GCC) | 7.5 / 8.8 | 7.3 / 9.0 | 4.8 / 8.5 | 4.8 / 8.6 | 7.3 / 9.1 | 4.8 / 8.6 | 4.6 / 7.5 |
| 4 | `avx512bw` (GCC) | 10.1 / 7.2 | 9.6 / 7.6 | 9.4 / 7.6 | 8.6 / 7.3 | 9.4 / 7.9 | 8.4 / 7.3 | 7.4 / 6.7 |
| 4 | `avx512bw` (Clang) | 10.5 / 8.9 | 9.8 / 9.5 | 9.5 / 9.4 | 9.2 / 8.8 | 9.5 / 9.6 | 9.1 / 8.8 | 7.8 / 7.9 |
| 4 | `avx2` (GCC) | 5.6 / 4.9 | 5.3 / 5.3 | 5.1 / 5.3 | 5.0 / 5.3 | 5.7 / 5.5 | 5.0 / 5.3 | 4.7 / 5.0 |
| 4 | `sse2` (GCC) | 4.5 / 3.2 | 4.4 / 3.3 | 4.4 / 3.3 | 4.3 / 3.3 | 4.5 / 3.3 | 4.3 / 3.3 | 4.2 / 3.2 |
| 4 | `kcb` (GCC) | 7.3 / 8.2 | 6.3 / 8.7 | 5.7 / 8.7 | 4.4 / 8.5 | 7.1 / 9.0 | 4.4 / 8.4 | 4.3 / 7.6 |
| 8 | `avx512bw` (GCC) | 7.7 / 7.1 | 7.8 / 7.3 | 7.4 / 7.3 | 7.4 / 7.4 | 7.4 / 7.7 | 6.9 / 7.2 | 6.2 / 6.5 |
| 8 | `avx512bw` (Clang) | 7.3 / 9.1 | 7.3 / 9.0 | 7.2 / 9.0 | 7.2 / 9.2 | 7.1 / 9.3 | 6.9 / 8.5 | 6.5 / 7.7 |
| 8 | `avx2` (GCC) | 5.3 / 5.0 | 5.0 / 5.0 | 4.8 / 5.1 | 4.8 / 5.2 | 4.8 / 5.4 | 4.6 / 5.2 | 4.5 / 5.0 |
| 8 | `sse2` (GCC) | 4.2 / 3.1 | 4.2 / 3.1 | 4.0 / 3.1 | 4.0 / 3.1 | 4.2 / 3.2 | 4.0 / 3.1 | 3.9 / 3.1 |
| 8 | `kcb` (GCC) | 6.0 / 6.9 | 5.5 / 7.1 | 4.9 / 7.2 | 5.0 / 7.3 | 6.0 / 7.4 | 4.0 / 7.2 | 3.9 / 6.7 |

The `avx512bw` encoder used to go through mask registers (`vptestmb`, `kmovq`).  Compared with that (a4933b5), the current one is 1.7–3.0× as fast here with GCC and 1.3–1.6× with Clang (Zen 4, GCC: 1.5–2.2×).

### POWER9 (`ppc64le`, 2.3–3.8 GHz, 64 KiB pages, GCC 9.4 `-O3 -mcpu=power9`)

**4.0 MiB (`memcpy`: 43 GB/s) and 64.0 MiB (`memcpy`: 13.0 GB/s):**

| `elem_size` | working set | impl | 8K | 56K | 64K | 128K | 248K | 256K | 512K |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | 4 MiB | `vsx` | 6.9 / 5.8 | 7.1 / 6.0 | 7.1 / 6.0 | 7.1 / 6.0 | 7.0 / 6.0 | 7.0 / 6.0 | 7.1 / 5.8 |
| 1 | 4 MiB | `kcb` (scalar) | 1.4 / 1.6 | 1.4 / 1.6 | 1.5 / 1.6 | 1.4 / 1.6 | 1.3 / 1.6 | 1.4 / 1.6 | 1.5 / 1.6 |
| 2 | 4 MiB | `vsx` | 5.1 / 4.5 | 5.2 / 4.8 | 5.2 / 4.8 | 5.2 / 4.8 | 5.2 / 4.9 | 5.2 / 4.8 | 5.2 / 4.8 |
| 2 | 4 MiB | `kcb` (scalar) | 1.3 / 1.3 | 1.3 / 1.4 | 1.3 / 1.4 | 1.3 / 1.4 | 1.3 / 1.4 | 1.3 / 1.4 | 1.3 / 1.4 |
| 4 | 4 MiB | `vsx` | 4.5 / 4.5 | 4.7 / 4.7 | 4.7 / 4.7 | 4.7 / 4.7 | 4.7 / 4.7 | 4.7 / 4.7 | 4.7 / 4.7 |
| 4 | 4 MiB | `kcb` (scalar) | 1.3 / 1.4 | 1.3 / 1.4 | 1.2 / 1.4 | 1.3 / 1.4 | 1.3 / 1.4 | 1.3 / 1.4 | 1.3 / 1.4 |
| 8 | 4 MiB | `vsx` | 4.3 / 4.0 | 4.5 / 4.0 | 4.4 / 4.0 | 4.4 / 4.1 | 4.5 / 4.1 | 4.5 / 4.1 | 4.5 / 4.0 |
| 8 | 4 MiB | `kcb` (scalar) | 0.8 / 1.0 | 0.8 / 1.0 | 0.8 / 1.0 | 0.8 / 1.1 | 0.8 / 1.1 | 0.8 / 1.0 | 0.8 / 1.0 |
| 1 | 64 MiB | `vsx` | 6.3 / 4.9 | 6.3 / 5.8 | 6.3 / 5.7 | 6.3 / 5.9 | 6.3 / 6.0 | 6.4 / 5.9 | 6.4 / 5.8 |
| 1 | 64 MiB | `kcb` (scalar) | 1.4 / 1.5 | 1.4 / 1.6 | 1.4 / 1.6 | 1.4 / 1.6 | 1.4 / 1.6 | 1.4 / 1.6 | 1.4 / 1.6 |
| 2 | 64 MiB | `vsx` | 4.3 / 3.5 | 4.5 / 4.2 | 4.5 / 4.2 | 4.5 / 4.2 | 4.4 / 4.3 | 4.4 / 4.3 | 4.4 / 4.3 |
| 2 | 64 MiB | `kcb` (scalar) | 1.1 / 1.2 | 1.2 / 1.3 | 1.1 / 1.4 | 1.2 / 1.4 | 1.3 / 1.4 | 1.3 / 1.4 | 1.3 / 1.4 |
| 4 | 64 MiB | `vsx` | 4.2 / 3.7 | 4.3 / 4.0 | 4.3 / 4.0 | 4.3 / 4.2 | 4.3 / 4.3 | 4.4 / 4.2 | 4.3 / 4.3 |
| 4 | 64 MiB | `kcb` (scalar) | 1.2 / 1.3 | 1.2 / 1.4 | 1.1 / 1.4 | 1.2 / 1.4 | 1.3 / 1.4 | 1.2 / 1.4 | 1.2 / 1.4 |
| 8 | 64 MiB | `vsx` | 4.1 / 3.8 | 4.3 / 3.5 | 4.2 / 3.5 | 4.2 / 3.7 | 4.2 / 4.0 | 4.2 / 3.9 | 4.2 / 3.8 |
| 8 | 64 MiB | `kcb` (scalar) | 0.8 / 1.0 | 0.8 / 1.0 | 0.8 / 1.0 | 0.8 / 1.0 | 0.8 / 1.0 | 0.8 / 1.0 | 0.8 / 1.0 |

- Without `-mcpu=power9` (the Ubuntu GCC default is POWER8 code) `vsx` runs 10–20% slower.
- There is no special case for 4 KiB plane strides: a 1 KiB tile for them (up to a4933b5) made those sizes slower, by up to 13% in encode and 9% in decode in 4 MiB, and by up to 12% and 22% in 64 MiB.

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
