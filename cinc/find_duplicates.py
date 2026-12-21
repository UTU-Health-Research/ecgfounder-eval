"""
List the test recordings that are copies of another recording.

Some Challenge 2021 recordings occur more than once under different names (for
example in CPSC 2018 and in CPSC-Extra), so copies of one ECG can end up in
both train and test. Two recordings are copies when their raw signals are
identical (same shape, same values). A test recording is listed when

  in_train_or_val     its signal also occurs in train or validation;
  repeat_in_test      it is a second or later copy within test (the first copy,
                      in split-file order, is kept);
  conflicting_labels  its signal occurs more than once in test with different
                      labels (all copies are listed).

    python cinc/find_duplicates.py      # after prepare_data.py

Writes data/cinc/test_exclusions.csv; run.py leaves these recordings out of the
test set.
"""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import loadmat

from run import CODES, read_dataset

DATASETS = ["Chapman", "CPSC", "G12EC", "PTB"]


def signal_hash(path):
    x = np.asarray(loadmat(path)["val"])
    return hashlib.sha1(str(x.shape).encode() + x.tobytes()).hexdigest()


def exclusions(df) -> pd.DataFrame:
    """df: record, split, hash and the label columns, in split-file order."""
    splits = df.groupby("hash")["split"].agg(set)
    rows = []
    for h, group in df[df["split"] == "test"].groupby("hash", sort=False):
        if splits[h] & {"train", "val"}:
            rows += [(r, "in_train_or_val") for r in group["record"]]
        elif len(group) > 1 and (group[CODES].nunique() > 1).any():
            rows += [(r, "conflicting_labels") for r in group["record"]]
        else:
            rows += [(r, "repeat_in_test") for r in group["record"].iloc[1:]]
    return pd.DataFrame(rows, columns=["record", "reason"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data/cinc"),
                    help="folder with the CSVs written by prepare_data.py")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    parts = []
    for name in DATASETS:
        df = read_dataset(args.data_dir, name)
        with ThreadPoolExecutor(args.workers) as pool:
            df["hash"] = list(pool.map(signal_hash, df["path"]))
        found = exclusions(df)
        found.insert(0, "dataset", name)
        parts.append(found)
        print(f"{name:8s} test {(df['split'] == 'test').sum():5d}  listed {len(found):4d}  "
              f"{found['reason'].value_counts().to_dict()}")
    out = args.data_dir / "test_exclusions.csv"
    pd.concat(parts).to_csv(out, index=False)
    print(f"-> {out}")


if __name__ == "__main__":
    main()
