#!/usr/bin/env python3
"""
STEP 6 -- train and evaluate the detectors.

  * Decision tree (entropy criterion ~ the paper's J48/C4.5)
  * Random forest (instructor comment: "a comparison with random forest would be nice")

Two evaluations:
  (a) 10-fold stratified CV            -- same protocol as the paper
  (b) 10-fold GROUPED CV by program    -- every run of a held-out program (op+dtype, all
      3 variants) is unseen during training. Stricter: it tests new code, not just new runs.

Outputs (results/):  ml_report.txt, tree.png, tree.txt, feature_importance.csv/png,
                     confusion_<model>_<cv>.png ;  models in models/.
"""
import argparse
import json
import os
import sys

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.metrics import (accuracy_score, classification_report,  # noqa: E402
                             confusion_matrix, ConfusionMatrixDisplay)
from sklearn.model_selection import GroupKFold, StratifiedKFold, cross_val_predict  # noqa: E402
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import make_features  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["good", "bad_fs", "bad_ma"]


def models():
    return {
        "decision_tree": DecisionTreeClassifier(criterion="entropy", min_samples_leaf=5,
                                                random_state=0),
        "random_forest": RandomForestClassifier(n_estimators=300, min_samples_leaf=2,
                                                random_state=0, n_jobs=-1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "results", "train_runs.csv"))
    args = ap.parse_args()

    raw = pd.read_csv(args.data)
    df, feats, events = make_features(raw)
    X, y = df[feats].values, df["variant"].values
    groups = (df["op"] + "__" + df["dtype"]).values
    print("runs used: %d (of %d)   features: %s" % (len(df), len(raw), feats))

    res_dir = os.path.join(ROOT, "results")
    mod_dir = os.path.join(ROOT, "models")
    os.makedirs(res_dir, exist_ok=True)
    os.makedirs(mod_dir, exist_ok=True)
    rep = []
    rep.append("Dataset: %d runs, %d programs, class counts: %s" %
               (len(df), len(set(groups)), dict(pd.Series(y).value_counts())))
    rep.append("Features (event / instructions): %s\n" % ", ".join(feats))

    cvs = {"stratified10": (StratifiedKFold(10, shuffle=True, random_state=0), None),
           "grouped10": (GroupKFold(10), groups)}
    summary = []
    for mname, model in models().items():
        for cvname, (cv, g) in cvs.items():
            pred = cross_val_predict(model, X, y, cv=cv, groups=g)
            acc = accuracy_score(y, pred)
            # binary view: false sharing vs no false sharing
            yb, pb = (y == "bad_fs"), (pred == "bad_fs")
            tp, fp = int((yb & pb).sum()), int((~yb & pb).sum())
            fn, tn = int((yb & ~pb).sum()), int((~yb & ~pb).sum())
            summary.append((mname, cvname, acc, tp, fp, fn, tn))
            rep.append("=== %s | %s ===  accuracy = %.4f" % (mname, cvname, acc))
            rep.append("FS-vs-not: TP=%d FP=%d FN=%d TN=%d  (false-positive rate %.4f)" %
                       (tp, fp, fn, tn, fp / max(fp + tn, 1)))
            rep.append(classification_report(y, pred, labels=CLASSES, digits=4))
            cm = confusion_matrix(y, pred, labels=CLASSES)
            rep.append("confusion matrix (rows=true, cols=pred) %s\n%s\n" % (CLASSES, cm))
            disp = ConfusionMatrixDisplay(cm, display_labels=CLASSES)
            disp.plot(cmap="Blues", values_format="d")
            plt.title("%s, %s CV (acc %.3f)" % (mname, cvname, acc))
            plt.tight_layout()
            plt.savefig(os.path.join(res_dir, "confusion_%s_%s.png" % (mname, cvname)), dpi=150)
            plt.close()

    # final models on all data
    final = {}
    for mname, model in models().items():
        model.fit(X, y)
        final[mname] = model
        joblib.dump(model, os.path.join(mod_dir, mname + ".joblib"))
    with open(os.path.join(mod_dir, "features.json"), "w") as f:
        json.dump({"events": events, "features": feats, "classes": list(final["decision_tree"].classes_)}, f, indent=1)

    dt = final["decision_tree"]
    names = [f[2:] for f in feats]
    with open(os.path.join(res_dir, "tree.txt"), "w") as f:
        f.write(export_text(dt, feature_names=names, decimals=6))
    rep.append("Decision tree: depth %d, %d leaves. Features actually used: %s" % (
        dt.get_depth(), dt.get_n_leaves(),
        [names[i] for i in sorted(set(dt.tree_.feature[dt.tree_.feature >= 0]))]))
    plt.figure(figsize=(22, 11))
    plot_tree(dt, feature_names=names, class_names=list(dt.classes_), filled=True,
              max_depth=4, fontsize=8, impurity=False, proportion=True)
    plt.title("Decision tree (top 4 levels; full tree in tree.txt)")
    plt.savefig(os.path.join(res_dir, "tree.png"), dpi=150, bbox_inches="tight")
    plt.close()

    imp = pd.DataFrame({"feature": names,
                        "decision_tree": dt.feature_importances_,
                        "random_forest": final["random_forest"].feature_importances_})
    imp = imp.sort_values("random_forest", ascending=False)
    imp.to_csv(os.path.join(res_dir, "feature_importance.csv"), index=False)
    imp.set_index("feature").plot.barh(figsize=(8, 0.5 * len(names) + 2))
    plt.gca().invert_yaxis()
    plt.xlabel("importance")
    plt.tight_layout()
    plt.savefig(os.path.join(res_dir, "feature_importance.png"), dpi=150)
    plt.close()
    rep.append("\nFeature importance:\n" + imp.to_string(index=False))

    rep.append("\nSUMMARY  model | cv | accuracy | TP FP FN TN")
    for s in summary:
        rep.append("  %-14s %-13s %.4f   %d %d %d %d" % s)
    text = "\n".join(rep)
    with open(os.path.join(res_dir, "ml_report.txt"), "w") as f:
        f.write(text)
    print(text)
    print("\nwrote results/ml_report.txt, tree.png, tree.txt, feature_importance.*, confusion_*.png")


if __name__ == "__main__":
    main()
