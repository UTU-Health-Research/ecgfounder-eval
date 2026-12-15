#!/usr/bin/env python3
# check_patient_leaks.py
#
# Checks patient leakage across splits in a combined manifest CSV.
# Expects at least columns: split, patient
#
# Outputs:
# - summary counts per split
# - pairwise overlap counts and example patient IDs
# - optional CSVs listing leaked patients

import argparse
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_csv", required=True, help="Combined manifest containing multiple splits")
    ap.add_argument("--split_col", default="split")
    ap.add_argument("--patient_col", default="patient")
    ap.add_argument("--out_dir", default=None, help="If set, writes leak patient lists to this folder")
    ap.add_argument("--show_examples", type=int, default=20, help="How many example patient IDs to print per overlap")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest_csv)

    if args.split_col not in df.columns or args.patient_col not in df.columns:
        raise ValueError(
            f"Manifest must contain columns '{args.split_col}' and '{args.patient_col}'. "
            f"Found: {list(df.columns)[:30]}..."
        )

    df = df.copy()
    df[args.split_col] = df[args.split_col].astype(str)
    df[args.patient_col] = df[args.patient_col].astype(str)

    splits = sorted(df[args.split_col].unique())
    if len(splits) < 2:
        print(f"Only found {len(splits)} split(s): {splits}. Nothing to check.")
        return

    # patient sets by split
    split_patients = {s: set(df.loc[df[args.split_col] == s, args.patient_col].unique()) for s in splits}

    print("=== Split summary ===")
    for s in splits:
        n_rows = int((df[args.split_col] == s).sum())
        n_pat = len(split_patients[s])
        print(f"{s:10s} rows={n_rows:10d} unique_patients={n_pat:8d}")

    print("\n=== Pairwise patient overlaps (leaks) ===")
    any_leak = False
    overlaps = {}

    for i in range(len(splits)):
        for j in range(i + 1, len(splits)):
            a, b = splits[i], splits[j]
            inter = split_patients[a] & split_patients[b]
            overlaps[(a, b)] = inter
            n = len(inter)
            if n > 0:
                any_leak = True
                examples = sorted(list(inter))[:args.show_examples]
                print(f"{a} ∩ {b}: {n} leaked patients. Examples: {examples}")
            else:
                print(f"{a} ∩ {b}: 0")

    # Triple overlap (common leak across all)
    if len(splits) >= 3:
        common_all = set.intersection(*(split_patients[s] for s in splits))
        print("\n=== Patients present in ALL splits ===")
        print(f"count={len(common_all)} examples={sorted(list(common_all))[:args.show_examples]}")

    if args.out_dir:
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)

        # write pairwise leak lists
        for (a, b), inter in overlaps.items():
            if len(inter) == 0:
                continue
            out_path = out_dir / f"leak_patients_{a}_AND_{b}.csv"
            pd.Series(sorted(inter), name="patient").to_csv(out_path, index=False)

        # write per-patient split membership (useful for debugging)
        # Build mapping patient -> list of splits
        tmp = df[[args.patient_col, args.split_col]].drop_duplicates()
        membership = tmp.groupby(args.patient_col)[args.split_col].apply(lambda x: sorted(set(x))).reset_index()
        membership["n_splits"] = membership[args.split_col].apply(len)
        membership.rename(columns={args.patient_col: "patient", args.split_col: "splits"}, inplace=True)
        membership.to_csv(out_dir / "patient_split_membership.csv", index=False)

        print(f"\nWrote leak reports to: {out_dir}")

    print("\nRESULT:", "LEAKS FOUND" if any_leak else "NO LEAKS")

if __name__ == "__main__":
    main()