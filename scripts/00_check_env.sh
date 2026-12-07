#!/bin/bash
# STEP 1 -- inspect the machine (run it on Brooks itself).
# Writes results/env_report.txt. Send that file (or its contents) back.
cd "$(dirname "$0")/.." || exit 1
mkdir -p results
OUT=results/env_report.txt
[ -f config/env.sh ] && source config/env.sh

{
echo "===== HOST ====="; hostname; date
echo "===== CPU ====="
lscpu | grep -E "Architecture|Vendor ID|Model name|CPU family|Model:|Socket|Core|Thread|NUMA node|L1d|L2|L3|^CPU\(s\)"
echo -n "cache line size (bytes): "; cat /sys/devices/system/cpu/cpu0/cache/index0/coherency_line_size
echo "===== PERF ====="
echo -n "perf_event_paranoid: "; cat /proc/sys/kernel/perf_event_paranoid
which perf && perf --version
echo "--- basic perf stat test"
perf stat -x, -e cycles,instructions -- sleep 0.2 2>&1
echo "--- false-sharing related events in 'perf list'"
perf list 2>/dev/null | grep -i -E "hitm|xsnp|snoop|_fwd|remote_cache|ext_cache|int_cache|lcl_cache|memory_ordering|ls_any_fills|ls_dmnd_fills|ls_refills" | head -60
echo "--- perf c2c test"
perf c2c record -o /tmp/c2c_test_$$.data -- sleep 0.2 2>&1 | tail -3; rm -f /tmp/c2c_test_$$.data
echo "===== COMPILERS ====="
for c in clang gcc opt llvm-config cmake tmux screen; do echo -n "$c: "; which $c 2>/dev/null || echo "NOT FOUND"; done
clang --version 2>/dev/null | head -1
gcc --version 2>/dev/null | head -1
echo "versioned LLVM installs: $(ls /usr/bin/llvm-config-* /usr/lib/llvm-*/bin/llvm-config 2>/dev/null | tr "\n" " ")"
echo -n "llvm-config --version: "; llvm-config --version 2>/dev/null || echo none
echo -n "LLVM dev headers (PassPlugin.h): "; ls "$(llvm-config --includedir 2>/dev/null)/llvm/Passes/PassPlugin.h" 2>/dev/null || echo "NOT FOUND"
echo 'int main(){return 0;}' > /tmp/t_$$.c
clang -fopenmp /tmp/t_$$.c -o /tmp/t_$$ 2>&1 && echo "clang OpenMP: OK" || echo "clang OpenMP: FAILED"
gcc   -fopenmp /tmp/t_$$.c -o /tmp/t_$$ 2>&1 && echo "gcc OpenMP: OK"   || echo "gcc OpenMP: FAILED"
rm -f /tmp/t_$$ /tmp/t_$$.c
echo "===== PYTHON ====="
which python3; python3 --version
python3 -c "import sklearn, pandas, matplotlib, joblib; print('sklearn', sklearn.__version__, 'pandas', pandas.__version__)" 2>&1
echo "===== OTHER USERS / LOAD ====="; uptime; w -h | head -10
echo "===== SLURM / MODULES (may be absent) ====="
sinfo -s 2>&1 | head -20
module avail 2>&1 | grep -i -E "llvm|clang|gcc|python|anaconda|conda|perf|cmake" | head -30
echo "===== NETWORK (GitHub) ====="
timeout 20 git ls-remote https://github.com/kozyraki/phoenix 2>&1 | head -2
} 2>&1 | tee "$OUT"
echo
echo ">>> Saved to $OUT -- please send it back."
