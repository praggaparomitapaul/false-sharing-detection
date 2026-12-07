#!/usr/bin/env python3
"""
STEP 10 -- compare the LLVM pass (reads code) with the counter detector (watches runs).

Part B kernels  (needs results/pass_kernels_summary.csv and results/partb_runs_pred.csv)
  For each kernel and each -O level: designed label, detector label, pass warning.
  Pass "conservative" = any warning, "strict" = a hot, strong-rule warning.
Phoenix         (needs results/pass_phoenix_summary.csv and results/phoenix_runs_pred.csv)

Writes results/partB_table.csv, results/partB_disagreements.csv, results/phoenix_table.csv,
and prints/saves results/comparison_summary.txt.
"""
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = lambda f: os.path.join(ROOT, "results", f)  # noqa: E731
DET = "random_forest"  # detector used as the run-time reference (change to decision_tree if wanted)


def conf(truth, pred):
    t, p = truth.astype(bool), pred.astype(bool)
    tp, fp = int((t & p).sum()), int((~t & p).sum())
    fn, tn = int((t & ~p).sum()), int((~t & ~p).sum())
    agree = (tp + tn) / max(len(t), 1)
    return "TP=%3d FP=%3d FN=%3d TN=%3d  agreement=%.3f" % (tp, fp, fn, tn, agree)


def partb(out):
    s_path, d_path = R("pass_kernels_summary.csv"), R("partb_runs_pred.csv")
    if not (os.path.exists(s_path) and os.path.exists(d_path)):
        out.append("Part B: missing %s or %s -- skipped" % (s_path, d_path))
        return
    s = pd.read_csv(s_path)
    s["pass_cons"] = s["n_warn"] > 0
    s["pass_strict"] = s["n_high"] > 0
    d = pd.read_csv(d_path)
    d["program"] = d["name"].str.replace(r"__O[0-9s]$", "", regex=True)
    d["det_fs"] = d[DET] == "bad_fs"
    d["det_dt_fs"] = d["decision_tree"] == "bad_fs"
    m = s.merge(d[["program", "opt", "det_fs", "det_dt_fs", DET, "decision_tree"]],
                on=["program", "opt"], how="inner")
    m["variant"] = m["program"].str.split("__").str[2]
    m["designed_fs"] = m["variant"] == "bad_fs"
    m = m.sort_values(["program", "opt"])
    m[["program", "opt", "variant", DET, "decision_tree", "pass_cons", "pass_strict",
       "n_warn", "n_high"]].to_csv(R("partB_table.csv"), index=False)

    out.append("=" * 78)
    out.append("PART B -- %d kernel builds; detector = %s" % (len(m), DET))
    out.append("(truth listed first; 'agreement' = fraction of programs where both say the same)")
    for opt, g in m.groupby("opt"):
        out.append("\n-O level: %s   (%d programs)" % (opt, len(g)))
        out.append("  detector  vs designed label   : " + conf(g["designed_fs"], g["det_fs"]))
        out.append("  pass-cons vs designed label   : " + conf(g["designed_fs"], g["pass_cons"]))
        out.append("  pass-strict vs designed label : " + conf(g["designed_fs"], g["pass_strict"]))
        out.append("  pass-cons vs detector         : " + conf(g["det_fs"], g["pass_cons"]))
        out.append("  pass-strict vs detector       : " + conf(g["det_fs"], g["pass_strict"]))

    # disagreements with a first guess at the reason
    det_o0 = m[m["opt"] == "O0"].set_index("program")["det_fs"].to_dict()
    rows = []
    for _, r in m.iterrows():
        if r["pass_cons"] == r["det_fs"]:
            continue
        if r["pass_cons"] and not r["det_fs"]:
            if r["designed_fs"] and r["opt"] != "O0" and det_o0.get(r["program"], False):
                why = "optimizer removed the sharing (FS at -O0, not at -%s); pass still warns" % r["opt"].lstrip("O")
            elif r["designed_fs"]:
                why = "layout shares a line but the detector did not see it (weak effect?)"
            else:
                why = "pass false positive (no false sharing in this design)"
        else:
            why = "pass missed it (pattern the heuristic does not follow)" if r["designed_fs"] \
                else "detector false positive (pass and design both say no FS)"
        rows.append({"program": r["program"], "opt": r["opt"], "variant": r["variant"],
                     "detector": r[DET], "pass_warnings": r["n_warn"], "reason_guess": why})
    dis = pd.DataFrame(rows)
    dis.to_csv(R("partB_disagreements.csv"), index=False)
    out.append("\nDisagreements pass(conservative) vs detector: %d  (results/partB_disagreements.csv)" % len(dis))
    if len(dis):
        out.append(dis.groupby(["opt", "reason_guess"]).size().to_string())


def phoenix(out):
    s_path, d_path = R("pass_phoenix_summary.csv"), R("phoenix_runs_pred.csv")
    if not (os.path.exists(s_path) and os.path.exists(d_path)):
        out.append("\nPhoenix: missing %s or %s -- skipped" % (s_path, d_path))
        return
    s = pd.read_csv(s_path)
    piv = s.pivot_table(index="program", columns="opt", values=["n_warn", "n_high"],
                        aggfunc="sum", fill_value=0)
    piv.columns = ["%s_%s" % (a, b) for a, b in piv.columns]
    d = pd.read_csv(d_path).rename(columns={"name": "program"})
    t = d.merge(piv, left_on="program", right_index=True, how="left")
    lib = piv[piv.index.str.startswith("lib:")]
    t.to_csv(R("phoenix_table.csv"), index=False)
    out.append("\n" + "=" * 78)
    out.append("PHOENIX -- detector vs pass, per program")
    cols = [c for c in ["program", "expected", "decision_tree", "random_forest"] if c in t.columns] + \
        sorted(c for c in t.columns if c.startswith("n_warn_") or c.startswith("n_high_"))
    out.append(t[cols].to_string(index=False))
    if len(lib):
        out.append("\nWarnings in the Phoenix runtime library (shared by all MapReduce versions):")
        out.append(lib.to_string())


def main():
    out = []
    partb(out)
    phoenix(out)
    text = "\n".join(out)
    with open(R("comparison_summary.txt"), "w") as f:
        f.write(text + "\n")
    print(text)
    print("\nwrote results/comparison_summary.txt")


if __name__ == "__main__":
    pd.set_option("display.width", 220)
    sys.exit(main())
