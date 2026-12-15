#!/usr/bin/env python3
import argparse
import tarfile
from pathlib import Path
from tqdm import tqdm
import io

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts_root", required=True,
                    help="Root directory containing icentia_p00..p10 folders")
    ap.add_argument("--out_dir", required=True, help="Output directory for combined split tars")
    ap.add_argument("--parts", default="00,01,02,03,04,05,06,07,08,09,10",
                    help="Comma-separated part ids to include (default 00..10)")
    ap.add_argument("--compresslevel", type=int, default=1, help="gzip level (1 fast, 6 default, 9 small)")
    args = ap.parse_args()

    parts_root = Path(args.parts_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    part_ids = [p.strip() for p in args.parts.split(",") if p.strip()]
    splits = ["train", "val", "test"]

    for split in splits:
        out_tar = out_dir / f"{split}_windows.tar.gz"
        print(f"\n=== Building {out_tar} ===")

        written = 0
        seen = set()  # avoid duplicates by final member name

        with tarfile.open(out_tar, mode="w:gz", compresslevel=args.compresslevel) as out_tf:
            for pid in part_ids:
                part_dir = parts_root / f"icentia_p{pid}"
                if not part_dir.exists():
                    print(f"[WARN] Missing part dir: {part_dir} (skipping)")
                    continue

                # NOTE: your real naming:
                # icentia_p00_train.tar.gz, icentia_p00_val.tar.gz, icentia_p00_test.tar.gz
                src_tar = part_dir / f"icentia_p{pid}_{split}.tar.gz"
                if not src_tar.exists():
                    print(f"[WARN] Missing split tar: {src_tar} (skipping)")
                    continue

                print(f"Adding from: {src_tar}")
                with tarfile.open(src_tar, mode="r:gz") as src_tf:
                    for m in tqdm(src_tf.getmembers(), desc=f"scan p{pid} {split}", leave=False):
                        if not m.isfile():
                            continue

                        name = m.name.lstrip("/")

                        # Ensure member stored as split/<filename>.npy
                        if name.startswith(f"{split}/"):
                            out_name = name
                        else:
                            out_name = f"{split}/{Path(name).name}"

                        if out_name in seen:
                            continue

                        f = src_tf.extractfile(m)
                        if f is None:
                            continue
                        data = f.read()

                        ti = tarfile.TarInfo(name=out_name)
                        ti.size = len(data)
                        out_tf.addfile(ti, fileobj=io.BytesIO(data))
                        seen.add(out_name)
                        written += 1

        print(f"Wrote {written} files to {out_tar}")

if __name__ == "__main__":
    main()