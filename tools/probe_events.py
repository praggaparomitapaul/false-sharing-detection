#!/usr/bin/env python3
"""
STEP 3 -- prove that some counter separates false sharing on THIS CPU, and pick the
event set used for the whole dataset.

For every candidate event it runs a few Good / Bad-FS / Bad-MA kernel triples and
reports (event count / instruction). A good false-sharing signal is much higher for
bad_fs than for both good and bad_ma.
Writes config/events.txt and results/probe_events.csv.  Run on an EXCLUSIVE compute node.
"""
import argparse
import csv
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perfrun import perf_stat, read_events, parse_result_line  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROBE_OPS = ["sum__f64", "dot__f64", "counter__u64", "hist4__u32", "linreg__f64"]
BASE_PREF = ["instructions", "cycles", "L1-dcache-load-misses", "LLC-load-misses"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--nfs", type=int, default=2, help="how many FS events to keep")
    ap.add_argument("--logn", type=int, default=22)
    ap.add_argument("--reps", type=int, default=16)
    args = ap.parse_args()

    bindir = os.path.join(ROOT, "kernels", "bin_train")
    cand_file = os.path.join(ROOT, "config", "candidate_events.txt")
    cands = read_events(cand_file) if os.path.exists(cand_file) else []
    # base cache events are probed too (they may also separate the classes)
    probe = list(dict.fromkeys(cands + ["L1-dcache-load-misses", "LLC-load-misses",
                                        "LLC-store-misses", "cache-misses"]))
    env = dict(os.environ, OMP_NUM_THREADS=str(args.threads))
    env.setdefault("OMP_PROC_BIND", "close")
    env.setdefault("OMP_PLACES", "cores")

    rows = []
    for ev in probe:
        rates = {"good": [], "bad_fs": [], "bad_ma": []}
        times = {"good": [], "bad_fs": [], "bad_ma": []}
        failed = False
        for op in PROBE_OPS:
            for var in rates:
                exe = os.path.join(bindir, "%s__%s" % (op, var))
                if not os.path.exists(exe):
                    print("missing", exe, "- run `make kernels` first"); sys.exit(1)
                vals = []
                for _ in range(args.repeats):
                    c, so, se, rc = perf_stat([exe, str(args.logn), str(args.reps)],
                                              ["instructions", "cycles", ev], env=env)
                    ins = c.get("instructions", (None,))[0]
                    v = c.get(ev, (None,))[0]
                    if rc != 0 or not ins or v is None:
                        failed = True
                        break
                    vals.append(v / ins)
                    t = parse_result_line(so).get("time_s")
                    if t:
                        times[var].append(float(t))
                if failed:
                    break
                rates[var].append(statistics.median(vals))
            if failed:
                break
        if failed:
            print("%-50s could not be measured, skipped" % ev)
            continue
        ratios = []
        for i in range(len(PROBE_OPS)):
            denom = max(rates["good"][i], rates["bad_ma"][i], 1e-12)
            ratios.append(rates["bad_fs"][i] / denom)
        score = statistics.median(ratios)
        row = {"event": ev,
               "good_per_ins": statistics.median(rates["good"]),
               "bad_fs_per_ins": statistics.median(rates["bad_fs"]),
               "bad_ma_per_ins": statistics.median(rates["bad_ma"]),
               "min_ratio": min(ratios), "median_ratio": score}
        rows.append(row)
        print("%-50s good=%.2e bad_fs=%.2e bad_ma=%.2e  bad_fs/other: median x%.1f min x%.1f"
              % (ev, row["good_per_ins"], row["bad_fs_per_ins"], row["bad_ma_per_ins"],
                 score, min(ratios)))

    if times["good"]:
        print("\n(last event) median kernel time  good=%.3fs  bad_fs=%.3fs  bad_ma=%.3fs" % (
            statistics.median(times["good"]), statistics.median(times["bad_fs"]),
            statistics.median(times["bad_ma"])))

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    with open(os.path.join(ROOT, "results", "probe_events.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["event", "good_per_ins", "bad_fs_per_ins",
                                          "bad_ma_per_ins", "min_ratio", "median_ratio"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    fs_rows = sorted([r for r in rows if r["event"] in cands and r["median_ratio"] >= 3],
                     key=lambda r: -r["median_ratio"])
    chosen_fs = [r["event"] for r in fs_rows[:args.nfs]]
    base = [e for e in BASE_PREF if e in ("instructions", "cycles")
            or any(r["event"] == e for r in rows)]
    final = base + [e for e in chosen_fs if e not in base]
    with open(os.path.join(ROOT, "config", "events.txt"), "w") as f:
        f.write("# chosen by probe_events.py\n")
        for e in final:
            f.write(e + "\n")
    print("\nFINAL event set written to config/events.txt:")
    for e in final:
        print("   ", e)
    if not chosen_fs:
        print("\nWARNING: no candidate event separated bad_fs by >=3x. Send me "
              "results/probe_events.csv before continuing.")


if __name__ == "__main__":
    main()
