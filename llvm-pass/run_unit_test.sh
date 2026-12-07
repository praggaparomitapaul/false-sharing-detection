#!/bin/bash
# STEP 8b -- check the pass on hand-written cases with known answers.
cd "$(dirname "$0")"
[ -f ../config/env.sh ] && source ../config/env.sh
LLVM_CONFIG=${LLVM_CONFIG:-llvm-config}
BIN=$($LLVM_CONFIG --bindir)
LINE=$(cat /sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size 2>/dev/null || echo 64)
mkdir -p build/test
for O in O0 O2; do
  $BIN/clang -$O -g -fopenmp -pthread -S -emit-llvm test/fs_test.c -o build/test/fs_test_$O.ll || exit 1
  $BIN/opt -load=build/FSDetect.so -load-pass-plugin=build/FSDetect.so -passes=fs-detect -fs-line-size=$LINE \
      -disable-output build/test/fs_test_$O.ll 2> build/test/warn_$O.txt
  echo "=== -$O raw output ==="; cat build/test/warn_$O.txt
  python3 test/check_unit.py test/fs_test.c build/test/warn_$O.txt $O
done
