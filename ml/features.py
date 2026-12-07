"""Turn raw perf counts into the model features: every event divided by instructions
(the normalisation used by Jayasena et al.)."""
import pandas as pd

META = {"name", "op", "dtype", "variant", "opt", "threads", "size", "logn", "reps", "repeat",
        "time_s", "checksum", "rc", "app", "version", "args", "label", "expected"}


def event_columns(df):
    return [c for c in df.columns
            if c not in META and not c.startswith("pct_") and c != "instructions"]


def make_features(df, events=None):
    df = df.copy()
    df = df[pd.to_numeric(df["rc"], errors="coerce") == 0]
    df["instructions"] = pd.to_numeric(df["instructions"], errors="coerce")
    df = df[df["instructions"] > 0]
    events = events or event_columns(df)
    feats = []
    for e in events:
        col = "r_" + e
        df[col] = pd.to_numeric(df[e], errors="coerce") / df["instructions"]
        feats.append(col)
    df = df.dropna(subset=feats)
    return df, feats, events
