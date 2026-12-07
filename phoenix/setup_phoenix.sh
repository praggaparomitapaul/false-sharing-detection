#!/bin/bash
# STEP 7a -- download and build Phoenix 2.0 (run on the LOGIN node: it needs internet).
# Instructor: "check to see if this code is still available" -> it is on GitHub (kozyraki/phoenix).
set -u
cd "$(dirname "$0")/.." || exit 1
[ -f config/env.sh ] && source config/env.sh
mkdir -p third_party
if [ ! -d third_party/phoenix ]; then
  git clone https://github.com/kozyraki/phoenix.git third_party/phoenix || {
    echo "git clone failed. Download https://github.com/kozyraki/phoenix/archive/refs/heads/master.zip"
    echo "on your laptop, scp it here and unzip it as third_party/phoenix"; exit 1; }
fi
P=third_party/phoenix/phoenix-2.0
[ -d "$P" ] || { echo "expected $P -- send me: ls third_party/phoenix"; exit 1; }
cd "$P"
echo "Phoenix commit: $(git -C .. rev-parse --short HEAD 2>/dev/null)"
# Modern GCC (>=10) defaults to -fno-common, which breaks this old code ("multiple definition").
if [ -f Defines.mk ] && ! grep -q "fcommon" Defines.mk; then
  sed -i 's/^\(CFLAGS[[:space:]]*=.*\)$/\1 -fcommon/' Defines.mk
fi
echo "---- Defines.mk ----"; cat Defines.mk
make -k 2>&1 | tee ../../../results/phoenix_build.log | tail -30
echo "---- executables built ----"
find tests -maxdepth 2 -type f -perm -u+x ! -name "*.sh" ! -name "*.o" | sort
