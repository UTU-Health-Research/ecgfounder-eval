#!/usr/bin/env python3
import argparse
import numpy as np
import pandas as pd

def round_robin_pick(df: pd.DataFrame, n_pick: int, seed: int) -> pd.DataFrame:
    """Pick n_pick rows maximizing unique patients via repeated 1-per-patient passes."""
    if n_pick <= 0 or df.empty:
        return df.iloc[0:0].copy()

    rng = np.random.default_rng(seed)

    by_patient = {}
    for pid, g in df.groupby("patient", sort=False):
        idx = g.index.to_numpy()
        rng.shuffle(idx)
        by_patient[pid] = idx.tolist()

    patients = list(by_patient.keys())
    rng.shuffle(patients)

    chosen = []
    while len(chosen) < n_pick:
        made_progress = False
        for pid in patients:
            if len(chosen) >= n_pick:
                break
            if by_patient[pid]:
                chosen.append(by_patient[pid].pop())
                made_progress = True
        if not made_progress:
            break

    return df.loc[chosen].copy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_in", required=True)
    ap.add_argument("--manifest_out", required=True)
    ap.add_argument("--cap", type=int, default=50_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--split", default="val", help="Which split to subsample (requires split column)")
    ap.add_argument("--label_cols", default="label_1,label_5,label_32",
                    help="Comma-separated HOT150 label columns to preserve proportions for")
    ap.add_argument("--shuffle_out", action="store_true")
    ap.add_argument("--keep_only_any_label", action="store_true",
                    help="Drop rows where all specified label_cols are 0 before sampling")
    args = ap.parse_args()

    df = pd.read_csv(args.manifest_in)

    # required columns
    for c in ["patient"]:
        if c not in df.columns:
            raise ValueError(f"Missing required column '{c}'")

    if args.split is not None:
        if "split" not in df.columns:
            raise ValueError("You provided --split but manifest has no 'split' column")
        df = df[df["split"] == args.split].copy()

    if df.empty:
        raise ValueError("No rows after split filtering")

    label_cols = [c.strip() for c in args.label_cols.split(",") if c.strip()]
    for c in label_cols:
        if c not in df.columns:
            raise ValueError(f"Missing label column '{c}' in manifest")

    # optional: keep only rows with at least one positive among label_cols
    if args.keep_only_any_label:
        any_pos = np.zeros(len(df), dtype=bool)
        for c in label_cols:
            any_pos |= (df[c].astype(int).to_numpy() == 1)
        before = len(df)
        df = df.loc[any_pos].copy()
        print(f"Dropped rows with no positives in {label_cols}: {before - len(df)}")
        if df.empty:
            raise ValueError("No rows left after keep_only_any_label filtering")

    # If already small enough
    if len(df) <= args.cap:
        out = df.copy()
        if args.shuffle_out:
            out = out.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
        out.to_csv(args.manifest_out, index=False)
        print(f"Input rows ({len(df)}) <= cap ({args.cap}). Wrote unchanged -> {args.manifest_out}")
        return

    # Define multilabel "counts" as number of positives per class column (not mutually exclusive)
    counts = {c: int(df[c].astype(int).sum()) for c in label_cols}
    total_pos = sum(counts.values())
    if total_pos == 0:
        raise ValueError(f"All specified label_cols have 0 positives: {label_cols}")

    # Target picks per class proportional to positive counts (multilabel-aware heuristic)
    # Note: Because rows can have multiple labels, this won't perfectly preserve marginal proportions,
    # but it works well in practice.
    raw_targets = {c: (counts[c] / total_pos) * args.cap for c in label_cols}
    targets = {c: int(np.floor(raw_targets[c])) for c in label_cols}

    # distribute remainder
    remainder = args.cap - sum(targets.values())
    if remainder > 0:
        frac_order = sorted(label_cols, key=lambda c: (raw_targets[c] - targets[c]), reverse=True)
        for c in frac_order[:remainder]:
            targets[c] += 1

    rng = np.random.default_rng(args.seed)

    selected_idx = set()
    selected_rows = []

    # Sample per class; avoid duplicates by index
    for c in label_cols:
        n_pick = targets[c]
        class_df = df[df[c].astype(int) == 1].copy()
        if class_df.empty or n_pick <= 0:
            continue

        # remove already selected
        class_df = class_df.loc[~class_df.index.isin(selected_idx)]
        pick_df = round_robin_pick(class_df, n_pick, seed=args.seed + (abs(hash(c)) % 100000))

        selected_idx.update(pick_df.index.tolist())
        selected_rows.append(pick_df)

    out = pd.concat(selected_rows, axis=0) if selected_rows else df.iloc[0:0].copy()

    # Top up if we didn’t reach cap (common due to overlap / limited data)
    if len(out) < args.cap:
        need = args.cap - len(out)
        remaining = df.loc[~df.index.isin(selected_idx)]
        extra = round_robin_pick(remaining, need, seed=args.seed + 99991)
        out = pd.concat([out, extra], axis=0)
        selected_idx.update(extra.index.tolist())

    # Final trim (if overshoot)
    if len(out) > args.cap:
        out = out.sample(n=args.cap, random_state=args.seed)

    out = out.reset_index(drop=True)

    if args.shuffle_out:
        out = out.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    out.to_csv(args.manifest_out, index=False)

    print("=== val_small_multilabel report ===")
    print(f"Split: {args.split}")
    print(f"Input rows: {len(df)}")
    print(f"Cap: {args.cap}")
    print(f"Output rows: {len(out)}")
    print(f"Unique patients output: {out['patient'].nunique()}")
    print("Positive counts in output:")
    for c in label_cols:
        print(f"  {c}: {int(out[c].astype(int).sum())}")

if __name__ == "__main__":
    main()