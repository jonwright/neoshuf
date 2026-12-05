CC ?= cc
CXX ?= c++
CFLAGS ?= -O3 -Wall -Wextra -Werror
BUILD ?= build

KCB_C ?= ../pac-zstd/third_party/kcb/src/bitshuffle.c
HAS_KCB := $(shell test -f "$(KCB_C)" && echo 1 || echo 0)

INCS = -Iinclude -Isrc

ifeq ($(HAS_KCB),1)
REF_OBJ = $(BUILD)/kcb_ref.o
REF_DEFS = -DHAVE_KCB_REF
else
REF_OBJ =
REF_DEFS =
endif

.PHONY: all check check-c89 check-san check-vsx-emu check-ppc64le check-win64 bench clean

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
	$(CC) $(CFLAGS) -std=c11 $(INCS) tests/test_vsx_emu.c -o $@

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

check-san: | $(BUILD)
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
	    -Wall -Wextra -Werror -std=c99 $(INCS) src/neoshuf.c tests/test_neoshuf.c \
	    -o $(BUILD)/test_neoshuf_san
	$(BUILD)/test_neoshuf_san quick
	$(CC) -O1 -g -fsanitize=address,undefined -fno-sanitize-recover=undefined \
	    -Wall -Wextra -Werror -std=c11 $(INCS) tests/test_vsx_emu.c \
	    -o $(BUILD)/test_vsx_emu_san
	$(BUILD)/test_vsx_emu_san

check-ppc64le:
	printf '#include "src/neoshuf_vsx.h"\nconst struct neoshuf_ops *nshuf_get_vsx(void) { return &neoshuf_ops_vsx; }\n' | \
	    clang-18 --target=powerpc64le-linux-gnu -mcpu=power9 -std=c99 -ffreestanding -O3 -Wall -Wextra -Werror -I. -c -x c - -o /dev/null
	printf '#include "src/neoshuf_vsx.h"\nconst struct neoshuf_ops *nshuf_get_vsx(void) { return &neoshuf_ops_vsx; }\n' | \
	    clang-18 --target=powerpc64le-linux-gnu -mcpu=power8 -std=c99 -ffreestanding -O3 -Wall -Wextra -Werror -I. -c -x c - -o /dev/null

check-win64:
	x86_64-w64-mingw32-gcc -O3 -std=c99 -Wall -Wextra -Werror $(INCS) src/neoshuf.c tests/test_neoshuf.c -o $(BUILD)/test_neoshuf.exe

bench: $(BUILD)/bench_neoshuf
	$(BUILD)/bench_neoshuf

clean:
	rm -rf $(BUILD) build-*
