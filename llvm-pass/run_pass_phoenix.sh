#!/bin/bash
# STEP 9b -- run the pass on every Phoenix source file (apps and runtime library).
# Output: results/pass_phoenix_warnings.csv, results/pass_phoenix_summary.csv
cd "$(dirname "$0")/.."
[ -f config/env.sh ] && source config/env.sh
LLVM_CONFIG=${LLVM_CONFIG:-llvm-config}
BIN=$($LLVM_CONFIG --bindir)
LINE=$(cat /sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size 2>/dev/null || echo 64)
PLUGIN=llvm-pass/build/FSDetect.so
P=third_party/phoenix/phoenix-2.0
[ -d $P ] || { echo "run phoenix/setup_phoenix.sh first"; exit 1; }
# Phoenix's own flags (minus -O and -Werror); fall back to -D_LINUX_
PFLAGS=$(cd $P && printf 'include Defines.mk\nprint:\n\t@echo $(CFLAGS)\n' | make -s -f - print 2>/dev/null | sed -e 's/-O[0-9s]//g' -e 's/-Werror//g')
[ -z "$PFLAGS" ] && PFLAGS="-D_LINUX_"
echo "Phoenix flags used: $PFLAGS"
mkdir -p results llvm-pass/build/ir_phoenix
W=results/pass_phoenix_warnings.csv; S=results/pass_phoenix_summary.csv
echo "opt,program,tag,module,file,line,func,rule,stride,line_size,loop_depth,hot,high" > $W
echo "opt,program,tag,module,n_warn,n_high" > $S
for f in $(find $P/src $P/tests -name "*.c" | sort); do
  case $f in */src/*) p="lib:$(basename $f .c)";; *) p=$(basename $f .c);; esac
  for O in ${PARTB_OPTS:-O0 O2 O3}; do
    ll=llvm-pass/build/ir_phoenix/$(echo $p | tr ':' '_')__$O.ll
    if ! $BIN/clang -$O -g $PFLAGS -I$P/include -pthread -S -emit-llvm $f -o $ll 2> $ll.err; then
      echo "compile failed: $f (-$O)  -> see $ll.err"; continue; fi
    out=$($BIN/opt -load=$PLUGIN -load-pass-plugin=$PLUGIN -passes=fs-detect -fs-line-size=$LINE -disable-output $ll 2>&1)
    echo "$out" | grep '^FSWARN,' | sed "s/^FSWARN,/$O,$p,FSWARN,/" >> $W
    echo "$out" | grep '^FSSUMMARY,' | sed "s/^FSSUMMARY,/$O,$p,FSSUMMARY,/" >> $S
  done
done
echo "--- programs with warnings (opt,program,tag,module,n_warn,n_high) ---"
awk -F, 'NR>1 && $5>0' $S
