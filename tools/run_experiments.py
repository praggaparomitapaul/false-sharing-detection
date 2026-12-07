#!/usr/bin/env python3
"""
STEP 5 / STEP 9 -- run kernels under perf stat and write one CSV row per run.

  --mode train : kernels/bin_train   -> results/train_runs.csv
                 (default: threads 2,4,8 x sizes S,L x 5 repeats  = 180*3*2*5 = 5400 runs)
  --mode partb : kernels/bin_partb   -> results/partb_runs.csv
                 (default: threads 8 x size L x 3 repeats, every -O level)

Raw counts are stored; dividing by instructions is done in ml/features.py
(instructor: "perf won't do this by default").  The script can be re-run: runs already
in the CSV are skipped, so a job that hit its time limit just continues.
"""
import argparse
import csv
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from perfrun import perf_stat, read_events, parse_result_line  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def parse_sizes(s):
    out = []
    for part in s.split(","):
        tag, logn, reps = part.split(":")
        out.append((tag, int(logn), int(reps)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["train", "partb"], default="train")
    ap.add_argument("--threads", default=None, help="e.g. 2,4,8")
    ap.add_argument("--sizes", default=None, help="tag:log2n:reps,...  e.g. S:18:256,L:22:16")
    ap.add_argument("--repeats", type=int, default=None)
    ap.add_argument("--events", default=os.path.join(ROOT, "config", "events.txt"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--only", default=None, help="substring filter on binary names (testing)")
    ap.add_argument("--timeout", type=int, default=300)
    args = ap.parse_args()

    if args.mode == "train":
        bindir = os.path.join(ROOT, "kernels", "bin_train")
        threads = args.threads or "2,4,8"
        sizes = args.sizes or "S:18:256,L:22:16"
        repeats = args.repeats or 5
        out = args.out or os.path.join(ROOT, "results", "train_runs.csv")
    else:
        bindir = os.path.join(ROOT, "kernels", "bin_partb")
        threads = args.threads or "8"
        sizes = args.sizes or "L:22:16"
        repeats = args.repeats or 3
        out = args.out or os.path.join(ROOT, "results", "partb_runs.csv")

    threads = [int(t) for t in threads.split(",")]
    sizes = parse_sizes(sizes)
    events = read_events(args.events)
    if "instructions" not in events:
        events = ["instructions"] + events
    bins = sorted(b for b in os.listdir(bindir) if os.access(os.path.join(bindir, b), os.X_OK))
    if args.only:
        bins = [b for b in bins if args.only in b]
    if not bins:
        print("no binaries in", bindir); sys.exit(1)

    jobs = [(b, t, s, r) for b in bins for t in threads for s in sizes for r in range(repeats)]
    random.Random(12345).shuffle(jobs)  # random order: drift/noise does not line up with a class

    os.makedirs(os.path.dirname(out), exist_ok=True)
    fields = ["name", "op", "dtype", "variant", "opt", "threads", "size", "logn", "reps",
              "repeat", "time_s", "checksum", "rc"] + events + ["pct_" + e for e in events]
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            for row in csv.DictReader(f):
                done.add((row["name"], row["threads"], row["size"], row["repeat"]))
    newfile = not os.path.exists(out)
    fh = open(out, "a", newline="")
    w = csv.DictWriter(fh, fieldnames=fields)
    if newfile:
        w.writeheader()

    todo = [j for j in jobs if (j[0], str(j[1]), j[2][0], str(j[3])) not in done]
    print("%d binaries, %d total runs, %d already done, %d to run" %
          (len(bins), len(jobs), len(jobs) - len(todo), len(todo)))
    print("events:", ",".join(events))
    t_start = time.time()
    for k, (b, t, (tag, logn, reps), r) in enumerate(todo):
        parts = b.split("__")
        op, dt, var = parts[0], parts[1], parts[2]
        opt = parts[3] if len(parts) > 3 else "O2"
        env = dict(os.environ, OMP_NUM_THREADS=str(t))
        env.setdefault("OMP_PROC_BIND", "close")
        env.setdefault("OMP_PLACES", "cores")
        counts, so, se, rc = perf_stat([os.path.join(bindir, b), str(logn), str(reps)],
                                       events, env=env, timeout=args.timeout)
        res = parse_result_line(so)
        row = {"name": b, "op": op, "dtype": dt, "variant": var, "opt": opt, "threads": t,
               "size": tag, "logn": logn, "reps": reps, "repeat": r,
               "time_s": res.get("time_s", ""), "checksum": res.get("checksum", ""), "rc": rc}
        for e in events:
            v, pct = counts.get(e, (None, None))
            row[e] = "" if v is None else int(v)
            row["pct_" + e] = "" if pct is None else pct
        w.writerow(row)
        fh.flush()
        if rc != 0 and k < 5:
            print("WARNING run failed rc=%s: %s\n%s" % (rc, b, se[-500:]))
        if (k + 1) % 50 == 0 or k + 1 == len(todo):
            el = time.time() - t_start
            print("  %d/%d runs  elapsed %.1f min  est. remaining %.1f min" %
                  (k + 1, len(todo), el / 60, el / (k + 1) * (len(todo) - k - 1) / 60), flush=True)
    fh.close()
    print("wrote", out)


if __name__ == "__main__":
    main()
