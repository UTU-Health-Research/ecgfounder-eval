#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

def find_record_files(root: Path, name: str) -> list[Path]:
    return sorted(p for p in root.rglob(name) if p.is_file())

def iter_lines(record_path: Path):
    with record_path.open("r", encoding="utf-8", errors="replace") as f:
        for line in f:
            item = line.strip()
            if item:
                yield item

def source_to_path(root: Path, record_file: Path) -> str:
    """
    Convert /root/p10000/RECORDS -> 'p10000'
    (i.e., the parent directory name of the RECORD file)
    """

    return record_file.parent.name

def collate_unique(root: Path, record_name: str, output: Path, include_source: bool) -> tuple[int,int,int]:
    record_files = find_record_files(root, record_name)
    output.parent.mkdir(parents=True, exist_ok=True)

    seen: set[tuple[str, ...]] = set()
    written = skipped = 0

    with output.open("w", encoding="utf-8", newline="\n") as out:
        if include_source:
            out.write("path,record\n")   
        else:
            out.write("record\n")

        for rp in record_files:
            path_val = source_to_path(root, rp)  # e.g., "p10000"
            for rec in iter_lines(rp):
                row = (path_val, rec) if include_source else (rec,)
                if row in seen:
                    skipped += 1
                    continue
                seen.add(row)

                if include_source:
                    out.write(f"{path_val},{rec}\n")
                else:
                    out.write(f"{rec}\n")
                written += 1

    return len(record_files), written, skipped

def main():
    ap = argparse.ArgumentParser(description="Collate newline-based RECORD files into a unique CSV.")
    ap.add_argument("root", type=Path, help="Root directory to search under")
    ap.add_argument("-o", "--output", type=Path, default=Path("collated_RECORD_unique.csv"))
    ap.add_argument("--name", default="RECORDS", help="Record filename to search for (default: RECORDS)")
    ap.add_argument("--no-source", action="store_true",
                    help="Do not include path column; dedupe across all files by entry only")
    args = ap.parse_args()

    nfiles, written, skipped = collate_unique(
        root=args.root,
        record_name=args.name,
        output=args.output,
        include_source=not args.no_source,
    )
    print(f"Found {nfiles} {args.name} file(s). Wrote {written} unique row(s), skipped {skipped} duplicate(s).")

if __name__ == "__main__":
    main()