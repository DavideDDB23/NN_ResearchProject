# Per-input oracle savings vs M2 at severity 3 (24 networks, 15 standard corruptions, 5 splits).
# Each input leaves at the earliest exit that agrees with exit 9 (consistency risk = 0).
# Usage: python scripts/02_offline/per_input_oracle.py

import argparse
import os

import pandas as pd

from eesavings.analysis import all_runs, fractions_of, load_logits, make_splits
from eesavings.data import CORRUPTIONS


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", default="outputs/offline/results.csv")
    parser.add_argument("--out-dir", default="outputs/offline")
    args = parser.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)

    splits = make_splits(5)
    rows = []
    for dataset, regime, seed in all_runs():
        fr = fractions_of(dataset)
        for corruption in CORRUPTIONS:
            preds = load_logits(dataset, regime, seed, corruption, 3).argmax(axis=2)
            first_agree = (preds != preds[:, -1:]).argmin(axis=1)  # 0-based; exit 9 always agrees
            for t, (_, _, ev) in enumerate(splits):
                rows.append({"dataset": dataset, "regime": regime, "seed": seed,
                             "corruption": corruption, "severity": 3, "split": t,
                             "oracle_savings": float(1.0 - fr[first_agree[ev]].mean())})

    oracle = pd.DataFrame(rows)
    oracle.to_csv(os.path.join(args.out_dir, "per_input_oracle.csv"), index=False)

    df = pd.read_csv(args.results, dtype={"l2": str})
    m2 = df[(df.method == "M2") & (df.severity == 3)].groupby("dataset").savings.mean()
    or_mean = oracle.groupby("dataset").oracle_savings.mean()
    summary = pd.DataFrame({"per_input_oracle": or_mean, "M2": m2})
    print("Severity 3 savings (24 networks, 15 corruptions, 5 splits):")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
