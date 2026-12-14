"""
Patient-level 80/20 train/test split of the VitalDB windows.

Patients are placed one at a time, largest first, into whichever split is
furthest below its target share of windows for the classes that patient has,
so that each class keeps roughly 20% of its windows in the test set.

    python vitaldb/split.py --data-dir data/vitaldb

Reads <data-dir>/windows.csv and writes <data-dir>/windows_split.csv with an
added 'split' column (train / test).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def greedy_split(counts: pd.DataFrame, labels, test_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    cols = labels + ["total"]
    target_train = counts[cols].sum(axis=0) * (1.0 - test_frac)
    target_test = counts[cols].sum(axis=0) * test_frac
    cur_train = pd.Series(0, index=cols, dtype=float)
    cur_test = pd.Series(0, index=cols, dtype=float)
    train_ids, test_ids = [], []

    for pid in counts["total"].sort_values(ascending=False).index:
        v = counts.loc[pid, cols].astype(float)
        train_def = ((target_train - cur_train) * (v > 0)).sum()
        test_def = ((target_test - cur_test) * (v > 0)).sum()
        train_def += 0.05 * (target_train["total"] - cur_train["total"])
        test_def += 0.05 * (target_test["total"] - cur_test["total"])
        if np.isclose(train_def, test_def):
            to_train = rng.random() < 1.0 - test_frac
        else:
            to_train = train_def > test_def
        if to_train:
            cur_train += v
            train_ids.append(pid)
        else:
            cur_test += v
            test_ids.append(pid)
    return train_ids, test_ids


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data/vitaldb"))
    ap.add_argument("--test-frac", type=float, default=0.20)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    df = pd.read_csv(args.data_dir / "windows.csv")
    labels = sorted(df["label"].dropna().unique().tolist())
    counts = df.groupby(["case_id", "label"]).size().unstack(fill_value=0)[labels]
    counts["total"] = counts.sum(axis=1)

    train_ids, test_ids = greedy_split(counts, labels, args.test_frac, args.seed)
    df["split"] = np.where(df["case_id"].isin(test_ids), "test", "train")
    df.to_csv(args.data_dir / "windows_split.csv", index=False)

    print(f"train {len(train_ids)} patients / {(df.split == 'train').sum()} windows, "
          f"test {len(test_ids)} patients / {(df.split == 'test').sum()} windows")
    print(pd.crosstab(df["label"], df["split"]).to_string())


if __name__ == "__main__":
    main()
