# patient_split.py
# Creates patient-wise train/val/test splits across multiple CSVs and saves one CSV per split.
#
# Input CSV format (columns): path,record
# - `path` denotes patient ID (e.g., p01000)
# - each patient has multiple rows (records), all must stay in the same split.

from pathlib import Path
import pandas as pd
import numpy as np
import glob

def make_patient_splits(
    input_csvs,
    out_dir,
    train=0.8,
    val=0.1,
    test=0.1,
    seed=42,
    patient_col="path",
):
    assert abs((train + val + test) - 1.0) < 1e-9, "train/val/test must sum to 1"

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Read and combine
    dfs = []
    for f in input_csvs:
        df = pd.read_csv(f)
        if patient_col not in df.columns:
            raise ValueError(f"{f} missing column '{patient_col}'. Found: {list(df.columns)}")
        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)

    # Ensure patient IDs are treated as strings
    all_df[patient_col] = all_df[patient_col].astype(str)

    # Unique patients
    patients = all_df[patient_col].drop_duplicates().to_numpy()

    # Shuffle patients deterministically
    rng = np.random.default_rng(seed)
    rng.shuffle(patients)

    n = len(patients)
    n_train = int(round(train * n))
    n_val = int(round(val * n))
    # ensure totals sum to n (put remainder into test)
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)
    n_test = n - n_train - n_val

    train_p = set(patients[:n_train])
    val_p   = set(patients[n_train:n_train + n_val])
    test_p  = set(patients[n_train + n_val:])

    # Split rows by patient
    train_df = all_df[all_df[patient_col].isin(train_p)].copy()
    val_df   = all_df[all_df[patient_col].isin(val_p)].copy()
    test_df  = all_df[all_df[patient_col].isin(test_p)].copy()

    # Optional: sort for nicer output (by patient then record if present)
    sort_cols = [c for c in [patient_col, "record"] if c in all_df.columns]
    if sort_cols:
        train_df = train_df.sort_values(sort_cols)
        val_df   = val_df.sort_values(sort_cols)
        test_df  = test_df.sort_values(sort_cols)

    # Save
    train_path = out_dir / "train.csv"
    val_path   = out_dir / "val.csv"
    test_path  = out_dir / "test.csv"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)

    # Also save patient lists (often useful)
    pd.Series(sorted(train_p), name="patient").to_csv(out_dir / "train_patients.csv", index=False)
    pd.Series(sorted(val_p),   name="patient").to_csv(out_dir / "val_patients.csv", index=False)
    pd.Series(sorted(test_p),  name="patient").to_csv(out_dir / "test_patients.csv", index=False)

    return {
        "n_patients": n,
        "n_train_patients": len(train_p),
        "n_val_patients": len(val_p),
        "n_test_patients": len(test_p),
        "n_rows_total": len(all_df),
        "n_rows_train": len(train_df),
        "n_rows_val": len(val_df),
        "n_rows_test": len(test_df),
        "train_csv": str(train_path),
        "val_csv": str(val_path),
        "test_csv": str(test_path),
    }


if __name__ == "__main__":

    import os, glob
    from pathlib import Path

    print("glob:", glob.glob("record_csvs/*.csv"))
    print("glob recursive:", glob.glob("record_csvs/**/*.csv", recursive=True))
    # Example usage:
    # Put your 10 csv files in a directory, e.g. data/csvs/*.csv
    input_csvs = sorted(glob.glob("record_csvs/*.csv"))  # change this glob

    stats = make_patient_splits(
        input_csvs=input_csvs,
        out_dir="splits",
        train=0.8,
        val=0.1,
        test=0.1,
        seed=42,
        patient_col="path",
    )
    print(stats)