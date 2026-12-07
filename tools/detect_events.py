#!/usr/bin/env python3
"""
STEP 2b -- find which hardware events exist on this CPU.

The paper's key event (Westmere "Snoop_Response.HITM") does not exist on modern CPUs
(instructor comment). This script searches `perf list` for its modern replacements,
tests that each one can actually be counted, and writes:
    config/candidate_events.txt   every usable false-sharing-related event
    config/events.txt             base events + the best few candidates (refined in STEP 3)
Run on a COMPUTE node.
"""
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perfrun import perf_stat  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

BASE = ["instructions", "cycles", "L1-dcache-load-misses", "LLC-load-misses",
        "LLC-store-misses", "cache-misses"]

# Ordered by how directly they measure "line was Modified in another core's cache".
FS_PATTERNS = [
    # Intel (Skylake-SP / Cascade Lake: xsnp_hitm; Ice Lake / Sapphire Rapids+: xsnp_fwd)
    r"^mem_load_l3_hit_retired\.xsnp_hitm$",
    r"^mem_load_l3_hit_retired\.xsnp_fwd$",
    r"^mem_load_uops_l3_hit_retired\.xsnp_hitm$",
    r"^mem_load_uops_llc_hit_retired\.xsnp_hitm$",
    r"^mem_load_l3_miss_retired\.remote_hitm$",
    r"^mem_load_l3_miss_retired\.remote_fwd$",
    r"^ocr\.demand_rfo\.l3_hit\.snoop_hitm$",
    r"^offcore_response\.demand_rfo\.l3_hit\.hitm_other_core$",
    r"^offcore_response\.demand_rfo\.llc_hit\.hitm_other_core$",
    r"^ocr\.demand_rfo\..*hitm.*$",
    r"^machine_clears\.memory_ordering$",
    r"^l2_rqsts\.rfo_miss$",
    r"^mem_load_l3_hit_retired\.xsnp_hit$",
    # AMD Zen (fills served by another core's cache)
    r"^ls_any_fills_from_sys\.(int_cache|ext_cache_local|ext_cache_remote|lcl_cache|rmt_cache).*$",
    r"^ls_dmnd_fills_from_sys\.(int_cache|ext_cache_local|ext_cache_remote|lcl_l2|lcl_cache).*$",
    r"^ls_refills_from_sys\.ls_mabresp_(lcl_cache|rmt_cache)$",
    r"^ls_st_commit_cancel2.*$",
    # anything else that looks relevant
    r".*hitm.*",
    r".*xsnp.*",
]


def perf_list_tokens():
    p = subprocess.run(["perf", "list"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                       universal_newlines=True)
    toks = []
    for line in p.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        tok = line.split()[0].lower()
        if re.match(r"^[a-z0-9_.\-]+$", tok):
            toks.append(tok)
    return list(dict.fromkeys(toks))


def usable(ev):
    counts, _, se, rc = perf_stat(["sleep", "0.05"], [ev], timeout=30)
    if rc != 0 or not counts:
        return False
    return any(v is not None for v, _ in counts.values())


def main():
    toks = perf_list_tokens()
    print("perf list returned %d event names" % len(toks))
    base_ok = [e for e in BASE if usable(e)]
    print("base events usable:", base_ok)
    if "instructions" not in base_ok:
        print("ERROR: cannot count 'instructions'. Check perf_event_paranoid / perf module.")
        sys.exit(1)

    cands = []
    for pat in FS_PATTERNS:
        for t in toks:
            if t not in cands and re.match(pat, t):
                cands.append(t)
    print("false-sharing candidates found in perf list: %d" % len(cands))
    good = []
    for c in cands[:40]:
        ok = usable(c)
        print("   %-55s %s" % (c, "OK" if ok else "not countable"))
        if ok:
            good.append(c)

    os.makedirs(os.path.join(ROOT, "config"), exist_ok=True)
    with open(os.path.join(ROOT, "config", "candidate_events.txt"), "w") as f:
        f.write("# usable false-sharing-related events (priority order)\n")
        for c in good:
            f.write(c + "\n")
    chosen = base_ok[:4] + good[:3]
    with open(os.path.join(ROOT, "config", "events.txt"), "w") as f:
        f.write("# provisional event set (STEP 3 probe_events.py refines it)\n")
        for c in chosen:
            f.write(c + "\n")
    print("\nwrote config/candidate_events.txt (%d) and config/events.txt:" % len(good))
    for c in chosen:
        print("   ", c)
    if not good:
        print("\nWARNING: no HITM-like event found. Send me the output of:  perf list > perf_list.txt")


if __name__ == "__main__":
    main()
