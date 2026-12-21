"""
Split each CinC dataset into 72/8/20 % train/validation/test by recording,
stratified on the 17 labels. Only 500 Hz recordings are used.

If an evaluated label (at least 5 positives in the dataset) has no positive in
validation, one randomly chosen positive is moved there from train. If a label
is still missing from a split, the next seed is tried.

    python cinc/split.py      # after prepare_data.py

Writes data/cinc/splits/<dataset>.csv (record, split). The split depends on the
order of the recordings in the CSVs of prepare_data.py.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

from run import CODES, FS, MIN_POSITIVES, SEED

DATASETS = ["Chapman", "CPSC", "G12EC", "PTB"]
SPLITS = ("train", "val", "test")
TEST_FRAC = 0.20
VAL_FRAC = 0.10              # of the recordings left after the test split (8 % of all)
MAX_SEED_TRIES = 100


def holdout(y, frac, seed):
    splitter = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=frac, random_state=seed)
    return next(splitter.split(np.zeros(len(y)), y))


def assign(y, evaluated, seed):
    rest, test = holdout(y, TEST_FRAC, seed)
    train, val = holdout(y[rest], VAL_FRAC, seed)
    split = np.full(len(y), "", dtype=object)
    split[test], split[rest[train]], split[rest[val]] = "test", "train", "val"

    rng = np.random.default_rng(seed)
    for j in np.flatnonzero(evaluated):
        if y[split == "val", j].sum() == 0:
            candidates = np.flatnonzero((split == "train") & (y[:, j] == 1))
            if len(candidates) >= 2:                     # keep at least one in train
                split[int(rng.choice(candidates))] = "val"
    return split


def make_split(df, seed=SEED):
    y = df[CODES].to_numpy(dtype=int)
    evaluated = y.sum(axis=0) >= MIN_POSITIVES
    for s in range(seed, seed + MAX_SEED_TRIES):
        split = assign(y, evaluated, s)
        if all(y[split == name][:, evaluated].sum(axis=0).min() >= 1 for name in SPLITS):
            return split
    raise RuntimeError("no seed gives every evaluated label a positive in every split")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data/cinc"),
                    help="folder with the CSVs written by prepare_data.py")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--overwrite", action="store_true", help="replace existing split files")
    args = ap.parse_args()

    out_dir = args.data_dir / "splits"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name in DATASETS:
        out = out_dir / f"{name}.csv"
        if out.exists() and not args.overwrite:
            print(f"{name:8s} kept existing {out}")
            continue
        df = pd.read_csv(args.data_dir / f"{name}.csv")
        df = df[df["fs"] == FS].reset_index(drop=True)
        table = pd.DataFrame({"record": [Path(p).stem for p in df["path"]],
                              "split": make_split(df, args.seed)})
        table.to_csv(out, index=False)
        print(f"{name:8s} {table['split'].value_counts().to_dict()}  -> {out}")


if __name__ == "__main__":
    main()
