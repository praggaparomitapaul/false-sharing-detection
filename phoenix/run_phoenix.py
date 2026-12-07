#!/usr/bin/env python3
"""
STEP 7c -- run EVERY Phoenix program under perf stat (instructor: "test it on all of them").

Every executable in phoenix-2.0/tests/* is run:
   <app>          MapReduce version  -> MAPRED_NPROCESSORS = 2,4,8
   <app>-pthread  plain pthreads     -> uses all cores (Phoenix decides)
   <app>-seq      sequential         -> 1 thread, a sanity "cannot have false sharing" case
Arguments come from phoenix/apps.csv (edit it if an app prints a usage message).
Output: results/phoenix_runs.csv  (then: python3 ml/predict.py --data results/phoenix_runs.csv --group name)
"""
import argparse
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "tools"))
from perfrun import perf_stat, read_events  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--phoenix", default=os.path.join(ROOT, "third_party", "phoenix", "phoenix-2.0"))
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--threads", default="2,4,8")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "phoenix_runs.csv"))
    a = ap.parse_args()

    apps = {}
    with open(os.path.join(ROOT, "phoenix", "apps.csv")) as f:
        for r in csv.DictReader(f):
            apps[r["app"]] = r
    inputs = os.path.join(ROOT, "phoenix", "inputs")
    events = read_events(os.path.join(ROOT, "config", "events.txt"))
    tests = os.path.join(a.phoenix, "tests")
    exes = []
    for d in sorted(os.listdir(tests)):
        dd = os.path.join(tests, d)
        if not os.path.isdir(dd):
            continue
        for fn in sorted(os.listdir(dd)):
            p = os.path.join(dd, fn)
            if os.path.isfile(p) and os.access(p, os.X_OK) and "." not in fn:
                exes.append(p)
    print("found %d Phoenix executables" % len(exes))

    scratch = os.path.join(ROOT, "results", "phoenix_scratch")
    os.makedirs(scratch, exist_ok=True)
    fields = ["name", "app", "version", "threads", "repeat", "rc", "time_s", "expected", "args"] \
        + events + ["pct_" + e for e in events]
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        for exe in exes:
            name = os.path.basename(exe)
            version = "pthread" if name.endswith("-pthread") else "seq" if name.endswith("-seq") else "mapreduce"
            app = name.replace("-pthread", "").replace("-seq", "")
            if app not in apps:
                print("SKIP %s (no entry in phoenix/apps.csv)" % name)
                continue
            argv = apps[app]["args"].replace("{IN}", inputs).split()
            tlist = [1] if version == "seq" else [int(t) for t in a.threads.split(",")]
            for t in tlist:
                for r in range(a.repeats):
                    env = dict(os.environ)
                    env["MAPRED_NPROCESSORS"] = str(t)   # MapReduce runtime thread count
                    env["FS_NTHREADS"] = str(t)          # pthread versions (patched in step 23)
                    t0 = time.time()
                    c, so, se, rc = perf_stat(["taskset", "-c", "0-%d" % (t - 1), exe] + argv, events, env=env, timeout=a.timeout,
                                              cwd=scratch)
                    el = time.time() - t0
                    row = {"name": name, "app": app, "version": version, "threads": t,
                           "repeat": r, "rc": rc, "time_s": "%.4f" % el,
                           "expected": "no_fs_1thread" if version == "seq" else apps[app]["expected"],
                           "args": " ".join(argv)}
                    for e in events:
                        v, pct = c.get(e, (None, None))
                        row[e] = "" if v is None else int(v)
                        row["pct_" + e] = "" if pct is None else pct
                    w.writerow(row)
                    fh.flush()
                    print("%-28s threads=%-4s rep=%d rc=%s %.2fs" % (name, t, r, rc, el), flush=True)
                    if rc != 0 and r == 0:
                        print("   stderr tail:", (se or so)[-400:].replace("\n", " | "))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
