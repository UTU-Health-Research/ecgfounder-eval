# 2_concat_manifests.py
import argparse
import glob
from pathlib import Path
import pandas as pd

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest_glob", required=True,
                    help='Glob for input manifests, e.g. "/scratch/user/windows/manifest_extracted_*.csv"')
    ap.add_argument("--out_csv", required=True, help="Output combined manifest CSV")
    ap.add_argument("--dedup", action="store_true",
                    help="Drop duplicate rows by (split, file) after concatenation")
    ap.add_argument("--filename_only", action="store_true",
                    help="Convert file column to filename only (strip any path)")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.manifest_glob))
    if not paths:
        raise FileNotFoundError(f"No manifest files matched: {args.manifest_glob}")

    dfs = []
    for p in paths:
        df = pd.read_csv(p)
        df["manifest_source"] = p
        dfs.append(df)

    out = pd.concat(dfs, ignore_index=True)

    # optional: strip path from file column
    if args.filename_only and "file" in out.columns:
        out["file"] = out["file"].astype(str).map(lambda s: Path(s).name)

    # optional: de-duplicate
    if args.dedup:
        if not {"split", "file"}.issubset(out.columns):
            raise ValueError("Need columns 'split' and 'file' to dedup.")
        before = len(out)
        out = out.drop_duplicates(subset=["split", "file"]).reset_index(drop=True)
        print(f"Dedup: {before} -> {len(out)} rows")

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(args.out_csv, index=False)

    print(f"Combined {len(paths)} manifests -> {args.out_csv}")
    print("Rows:", len(out))
    if "split" in out.columns:
        print("Rows per split:")
        print(out["split"].value_counts())

if __name__ == "__main__":
    main()