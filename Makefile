CC ?= cc
CXX ?= c++
CFLAGS ?= -O3 -Wall -Wextra -Werror
BUILD ?= build

# kcb reference (bench row and an extra test oracle): the first of these that exists
KCB_C ?= $(firstword $(wildcard ../pac-zstd/third_party/kcb/src/bitshuffle.c \
                                ../kalcutter_bitshuffle/src/bitshuffle.c))
HAS_KCB := $(shell test -f "$(KCB_C)" && echo 1 || echo 0)

INCS = -Iinclude -Isrc
# Multi-TU: each TU only for its lowest tier; GFNI and VBMI come from
# per-function target attributes (see NSHUF_TARGET in src/neoshuf_x86.h).
AVX2_FLAGS = -mavx2
AVX512_FLAGS = -mavx512f -mavx512bw -mavx512vl

ifeq ($(HAS_KCB),1)
REF_OBJ = $(BUILD)/kcb_ref.o
REF_DEFS = -DHAVE_KCB_REF
else
REF_OBJ =
REF_DEFS =
endif

.PHONY: all check check-c89 check-multi-tu check-san check-vsx-emu check-ppc64le check-win64 check-tag bench clean

all: $(BUILD)/libneoshuf.a

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/neoshuf.o: src/neoshuf.c include/neoshuf.h src/*.h | $(BUILD)
	$(CC) $(CFLAGS) -std=c99 $(INCS) -c src/neoshuf.c -o $@

$(BUILD)/libneoshuf.a: $(BUILD)/neoshuf.o
	$(AR) rcs $@ $^

$(BUILD)/kcb_ref.o: $(KCB_C) | $(BUILD)
	$(CC) -O3 -std=c99 -c $(KCB_C) -o $@

$(BUILD)/test_neoshuf: tests/test_neoshuf.c $(BUILD)/libneoshuf.a $(REF_OBJ)
	$(CC) $(CFLAGS) -std=c99 $(INCS) $(REF_DEFS) $^ -o $@

$(BUILD)/test_vsx_emu: tests/test_vsx_emu.c src/neoshuf_vsx.h src/neoshuf_scalar.h | $(BUILD)
	$(CC) $(CFLAGS) -Wno-psabi -Wno-unknown-warning-option -std=c11 $(INCS) tests/test_vsx_emu.c -o $@

$(BUILD)/bench_neoshuf: bench/bench_neoshuf.c $(BUILD)/libneoshuf.a $(REF_OBJ)
	$(CC) $(CFLAGS) -std=c99 $(INCS) $(REF_DEFS) $^ -o $@

check-c89: include/neoshuf.h include/neoshuf_kcb_compat.h
	$(CC) -std=c89 -pedantic -Wall -Wextra -Werror -Iinclude -fsyntax-only -x c include/neoshuf.h
	$(CXX) -std=c++98 -pedantic -Wall -Wextra -Werror -Iinclude -fsyntax-only -x c++ include/neoshuf.h
	$(CC) -std=c89 -pedantic -Wall -Wextra -Werror -Iinclude -fsyntax-only -x c include/neoshuf_kcb_compat.h
	$(CXX) -std=c++98 -pedantic -Wall -Wextra -Werror -Iinclude -fsyntax-only -x c++ include/neoshuf_kcb_compat.h

check-vsx-emu: $(BUILD)/test_vsx_emu
	$(BUILD)/test_vsx_emu

check: check-c89 $(BUILD)/test_neoshuf check-vsx-emu
	$(BUILD)/test_neoshuf

check-multi-tu: $(REF_OBJ) | $(BUILD)
	$(CC) $(CFLAGS) -std=c99 -DNEOSHUF_MULTI_TU -msse2 $(INCS) -c src/neoshuf.c -o $(BUILD)/mt_sse2.o
	$(CC) $(CFLAGS) -std=c99 -DNEOSHUF_MULTI_TU $(AVX2_FLAGS) $(INCS) -c src/neoshuf_x86_avx2.c -o $(BUILD)/mt_avx2.o
	$(CC) $(CFLAGS) -std=c99 -DNEOSHUF_MULTI_TU $(AVX512_FLAGS) $(INCS) -c src/neoshuf_x86_avx512.c -o $(BUILD)/mt_avx512.o
	$(CC) $(CFLAGS) -std=c99 $(INCS) $(REF_DEFS) tests/test_neoshuf.c \
	    $(BUILD)/mt_sse2.o $(BUILD)/mt_avx2.o $(BUILD)/mt_avx512.o $(REF_OBJ) -o $(BUILD)/test_neoshuf_mt
	$(BUILD)/test_neoshuf_mt

check-san: | $(BUILD)
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
	    -Wall -Wextra -Werror -std=c99 $(INCS) src/neoshuf.c tests/test_neoshuf.c \
	    -o $(BUILD)/test_neoshuf_san
	$(BUILD)/test_neoshuf_san quick
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
	    -Wall -Wextra -Werror -Wno-psabi -Wno-unknown-warning-option -std=c11 $(INCS) tests/test_vsx_emu.c \
	    -o $(BUILD)/test_vsx_emu_san
	$(BUILD)/test_vsx_emu_san

check-ppc64le:
	printf '#include "src/neoshuf_vsx.h"\nconst struct neoshuf_ops *nshuf_get_vsx(void) { return &neoshuf_ops_vsx; }\n' | \
	    clang-18 --target=powerpc64le-linux-gnu -mcpu=power9 -std=c99 -ffreestanding -O3 -Wall -Wextra -Werror -I. -c -x c - -o /dev/null
	printf '#include "src/neoshuf_vsx.h"\nconst struct neoshuf_ops *nshuf_get_vsx(void) { return &neoshuf_ops_vsx; }\n' | \
	    clang-18 --target=powerpc64le-linux-gnu -mcpu=power8 -std=c99 -ffreestanding -O3 -Wall -Wextra -Werror -I. -c -x c - -o /dev/null

check-win64: | $(BUILD)
	x86_64-w64-mingw32-gcc -O3 -std=c99 -Wall -Wextra -Werror $(INCS) src/neoshuf.c tests/test_neoshuf.c -o $(BUILD)/test_neoshuf.exe
	x86_64-w64-mingw32-gcc -O3 -std=c99 -Wall -Wextra -Werror -DNEOSHUF_MULTI_TU -msse2 $(INCS) -c src/neoshuf.c -o $(BUILD)/win_sse2.o
	x86_64-w64-mingw32-gcc -O3 -std=c99 -Wall -Wextra -Werror -DNEOSHUF_MULTI_TU $(AVX2_FLAGS) $(INCS) -c src/neoshuf_x86_avx2.c -o $(BUILD)/win_avx2.o
	x86_64-w64-mingw32-gcc -O3 -std=c99 -Wall -Wextra -Werror -DNEOSHUF_MULTI_TU $(AVX512_FLAGS) $(INCS) -c src/neoshuf_x86_avx512.c -o $(BUILD)/win_avx512.o
	x86_64-w64-mingw32-gcc -O3 -std=c99 -Wall -Wextra -Werror $(INCS) tests/test_neoshuf.c $(BUILD)/win_sse2.o $(BUILD)/win_avx2.o $(BUILD)/win_avx512.o -o $(BUILD)/test_neoshuf_mt.exe

# make check-tag TAG=v0.0.2: does the tag match the version in the header?
check-tag:
	@v=v$$(printf '#include "neoshuf.h"\n@NEOSHUF_VERSION\n' | $(CC) -E -P -Iinclude -x c - | \
	    sed -n '/^@/s/[^0-9.]//gp'); \
	if [ "$$v" = "$(TAG)" ]; then echo "tag $(TAG) matches include/neoshuf.h"; \
	else echo "error: tag is '$(TAG)' but include/neoshuf.h says $$v" >&2; exit 1; fi

# BENCH_ARGS: REPS BYTES OFFSET, e.g. make bench BENCH_ARGS="7 4194304 16"
bench: $(BUILD)/bench_neoshuf
ifneq ($(HAS_KCB),1)
	@echo "note: no kcb source found (set KCB_C=.../bitshuffle.c); benchmarking without the kcb row"
endif
	$(BUILD)/bench_neoshuf $(BENCH_ARGS)

clean:
	rm -rf $(BUILD) build-*
