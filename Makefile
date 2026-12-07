# False-sharing project build file.
#   make kernels   -> generate C sources + training binaries (FORCE_MEM=1, -O2)
#   make partb     -> Part B binaries at -O0/-O2/-O3 (FORCE_MEM=0)
#   make pass      -> build the LLVM pass plugin
#   make clean
#
# Override on the command line if needed, e.g.  make kernels CC=gcc

CC     ?= clang
# cache-line size of THIS machine (instructor: "doesn't have to be 64 bytes")
LINE   ?= $(shell cat /sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size 2>/dev/null || echo 64)
OMPFLAG ?= -fopenmp
TRAIN_OPT ?= -O2
PARTB_OPTS ?= O0 O2 O3

SRC_DIR   := kernels/src
BIN_TRAIN := kernels/bin_train
BIN_PARTB := kernels/bin_partb

.PHONY: all kernels gen partb pass clean info

all: kernels

info:
	@echo "CC=$(CC)  LINE=$(LINE)  OMPFLAG=$(OMPFLAG)"
	@$(CC) --version | head -1

gen:
	python3 kernels/gen_kernels.py $(SRC_DIR)

kernels: gen
	@mkdir -p $(BIN_TRAIN)
	@n=0; for f in $(SRC_DIR)/*.c; do \
	  b=$$(basename $$f .c); \
	  $(CC) $(TRAIN_OPT) $(OMPFLAG) -DLINE=$(LINE) -DFORCE_MEM=1 $$f -o $(BIN_TRAIN)/$$b || exit 1; \
	  n=$$((n+1)); \
	done; echo "built $$n training kernels in $(BIN_TRAIN) (LINE=$(LINE))"

partb: gen
	@mkdir -p $(BIN_PARTB)
	@n=0; for f in $(SRC_DIR)/*.c; do \
	  b=$$(basename $$f .c); \
	  for o in $(PARTB_OPTS); do \
	    $(CC) -$$o $(OMPFLAG) -DLINE=$(LINE) -DFORCE_MEM=0 $$f -o $(BIN_PARTB)/$${b}__$$o || exit 1; \
	    n=$$((n+1)); \
	  done; \
	done; echo "built $$n Part-B binaries in $(BIN_PARTB)"

pass:
	cd llvm-pass && ./build.sh

clean:
	rm -rf $(SRC_DIR) $(BIN_TRAIN) $(BIN_PARTB) llvm-pass/build
