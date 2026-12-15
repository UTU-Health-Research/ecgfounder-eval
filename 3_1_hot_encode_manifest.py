#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np
import pandas as pd

DEFAULT_MAP = {
    "y_normal": 1,
    "y_afib": 5,
    "y_aflut": 32,
}

def parse_map(map_str: str) -> dict[str, int]:
    out = {}
    for item in map_str.split(","):
        item = item.strip()
        if not item:
            continue
        k, v = item.split("=")
        out[k.strip()] = int(v.strip())
    return out

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Input multilabel manifest CSV")
    ap.add_argument("--output", required=True, help="Output HOT-150 multilabel CSV")
    ap.add_argument("--n_classes", type=int, default=150)
    ap.add_argument("--prefix", default="label_")
    ap.add_argument(
        "--map",
        default=",".join([f"{k}={v}" for k, v in DEFAULT_MAP.items()]),
        help="Mapping from manifest y_* columns to class index. Example: y_normal=1,y_afib=5,y_aflut=32",
    )
    ap.add_argument("--keep_only_mapped_positive", action="store_true")
    ap.add_argument("--file_basename_only", action="store_true")
    ap.add_argument("--dtype", default="uint8", choices=["uint8", "int8", "int16", "int32"])
    args = ap.parse_args()

    mapping = parse_map(args.map)
    df = pd.read_csv(args.input)

    missing = [col for col in mapping.keys() if col not in df.columns]
    if missing:
        raise SystemExit(f"Missing mapped y_* columns in input: {missing}")

    if args.file_basename_only and "file" in df.columns:
        df = df.copy()
        df["file"] = df["file"].astype(str).map(lambda s: Path(s).name)

    if args.keep_only_mapped_positive:
        pos_mask = np.zeros(len(df), dtype=bool)
        for ycol in mapping.keys():
            pos_mask |= (df[ycol].astype(int).to_numpy() == 1)
        before = len(df)
        df = df.loc[pos_mask].copy().reset_index(drop=True)
        print(f"Dropped rows with no mapped positives: {before - len(df)} (kept {len(df)})")

    n = len(df)
    C = int(args.n_classes)
    Y = np.zeros((n, C), dtype=np.dtype(args.dtype))

    for ycol, class_idx in mapping.items():
        if not (0 <= class_idx < C):
            raise SystemExit(f"Mapped class index out of range: {ycol} -> {class_idx} (C={C})")
        mask = df[ycol].astype(int).to_numpy() == 1
        Y[mask, class_idx] = 1

    # Build one-hot DataFrame all at once (no fragmentation)
    col_names = [f"{args.prefix}{c}" for c in range(C)]
    hot_df = pd.DataFrame(Y, columns=col_names)

    out = pd.concat([df.reset_index(drop=True), hot_df], axis=1)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.output, index=False)

    print(f"Wrote: {args.output}")
    print(f"Rows: {len(out)}")
    print("Mapped class positive counts:")
    for ycol, class_idx in mapping.items():
        print(f"  {ycol:12s} -> {args.prefix}{class_idx}: {int(Y[:, class_idx].sum())}")

if __name__ == "__main__":
    main()