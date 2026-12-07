#!/usr/bin/env python3
"""
Apply the trained models to new runs (Phoenix, or Part-B kernels).

  python3 ml/predict.py --data results/phoenix_runs.csv --group app,version
  python3 ml/predict.py --data results/partb_runs.csv   --group name,opt

Writes <data>_pred_runs.csv (one row per run) and <data>_pred.csv (majority vote per group).
"""
import argparse
import json
import os
import sys

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import make_features  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--group", required=True, help="comma-separated columns to vote over")
    args = ap.parse_args()

    meta = json.load(open(os.path.join(ROOT, "models", "features.json")))
    raw = pd.read_csv(args.data)
    df, feats, _ = make_features(raw, meta["events"])
    if len(df) == 0:
        print("no usable runs in", args.data); sys.exit(1)
    X = df[feats].values
    for m in ["decision_tree", "random_forest"]:
        model = joblib.load(os.path.join(ROOT, "models", m + ".joblib"))
        df["pred_" + m] = model.predict(X)
        if hasattr(model, "predict_proba"):
            cls = list(model.classes_)
            df["p_fs_" + m] = model.predict_proba(X)[:, cls.index("bad_fs")]

    base = os.path.splitext(args.data)[0]
    df.to_csv(base + "_pred_runs.csv", index=False)

    keys = args.group.split(",")
    rows = []
    for k, g in df.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        row = dict(zip(keys, k))
        row["runs"] = len(g)
        for m in ["decision_tree", "random_forest"]:
            vc = g["pred_" + m].value_counts()
            row[m] = vc.index[0]
            row[m + "_votes"] = " ".join("%s:%d" % (a, b) for a, b in vc.items())
            if "p_fs_" + m in g:
                row[m + "_mean_p_fs"] = round(g["p_fs_" + m].mean(), 3)
        for c in ["variant", "expected"]:
            if c in g.columns:
                row[c] = g[c].iloc[0]
        rows.append(row)
    out = pd.DataFrame(rows)
    out.to_csv(base + "_pred.csv", index=False)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    print("\nwrote", base + "_pred.csv")


if __name__ == "__main__":
    main()
