#!/bin/bash
# STEP 8a -- build the pass plugin against the LLVM on your PATH (or set LLVM_CONFIG).
set -e
cd "$(dirname "$0")"
[ -f ../config/env.sh ] && source ../config/env.sh
LLVM_CONFIG=${LLVM_CONFIG:-llvm-config}
BIN=$($LLVM_CONFIG --bindir)
CXX=${PASS_CXX:-$BIN/clang++}
[ -x "$CXX" ] || CXX=clang++
FLAGS="$($LLVM_CONFIG --cxxflags)"
[ "$($LLVM_CONFIG --has-rtti)" = "NO" ] && FLAGS="$FLAGS -fno-rtti"
mkdir -p build
echo "LLVM $($LLVM_CONFIG --version)  ($BIN)   compiler: $CXX"
$CXX -shared -fPIC -O2 $FLAGS FSDetect.cpp -o build/FSDetect.so
echo "built llvm-pass/build/FSDetect.so"
