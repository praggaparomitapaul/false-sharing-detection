#!/bin/bash
# STEP 9a -- run the pass on every generated kernel at -O0, -O2, -O3 (FORCE_MEM=0,
# i.e. the optimizer is free to keep accumulators in registers).
# Output: results/pass_kernels_warnings.csv, results/pass_kernels_summary.csv
cd "$(dirname "$0")/.."
[ -f config/env.sh ] && source config/env.sh
LLVM_CONFIG=${LLVM_CONFIG:-llvm-config}
BIN=$($LLVM_CONFIG --bindir)
LINE=$(cat /sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size 2>/dev/null || echo 64)
PLUGIN=llvm-pass/build/FSDetect.so
[ -f $PLUGIN ] || { echo "build the pass first (llvm-pass/build.sh)"; exit 1; }
[ -d kernels/src ] || python3 kernels/gen_kernels.py kernels/src
mkdir -p results llvm-pass/build/ir
W=results/pass_kernels_warnings.csv; S=results/pass_kernels_summary.csv
echo "opt,program,tag,module,file,line,func,rule,stride,line_size,loop_depth,hot,high" > $W
echo "opt,program,tag,module,n_warn,n_high" > $S
n=0
for f in kernels/src/*.c; do
  p=$(basename $f .c)
  for O in ${PARTB_OPTS:-O0 O2 O3}; do
    ll=llvm-pass/build/ir/${p}__$O.ll
    $BIN/clang -$O -g -fopenmp -DFORCE_MEM=0 -DLINE=$LINE -S -emit-llvm $f -o $ll || { echo "compile failed: $f"; continue; }
    out=$($BIN/opt -load=$PLUGIN -load-pass-plugin=$PLUGIN -passes=fs-detect -fs-line-size=$LINE -disable-output $ll 2>&1)
    echo "$out" | grep '^FSWARN,' | sed "s/^FSWARN,/$O,$p,FSWARN,/" >> $W
    echo "$out" | grep '^FSSUMMARY,' | sed "s/^FSSUMMARY,/$O,$p,FSSUMMARY,/" >> $S
    n=$((n+1))
  done
done
echo "analysed $n kernel builds"
echo "kernels with >=1 warning per level (conservative / strict):"
for O in ${PARTB_OPTS:-O0 O2 O3}; do
  c=$(awk -F, -v o=$O '$1==o && $5>0' $S | wc -l); h=$(awk -F, -v o=$O '$1==o && $6>0' $S | wc -l)
  echo "  -$O : $c / $h"
done
