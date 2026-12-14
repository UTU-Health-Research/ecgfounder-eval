"""
Build labels.csv for the pediatric dataset from the Figshare release.

Keeps the 12-lead recordings of AttributesDictionary.csv (in file order) and
translates each recording's AHA codes into text with ECGCode.csv. Codes with no
entry in ECGCode.csv are kept as they are written.

    python pediatric/prepare_data.py --data-dir data/pediatric

Writes <data-dir>/labels.csv with columns Filename, Patient_ID, Disease_desc.
"""
import argparse
from pathlib import Path

import pandas as pd


def split_codes(value) -> list:
    """Split an AHA_code cell into individual codes.

    Segments are ';'-separated and quoted. A segment such as 'A+B' lists two
    codes, unless it contains parentheses, in which case it is one combined code.
    """
    codes = []
    for seg in str(value).split(";"):
        seg = seg.strip().strip("'\"")
        if not seg:
            continue
        if "(" in seg and ")" in seg:
            codes.append(" ".join(seg.replace("+", " + ").split()))
        elif "+" in seg:
            codes += [c.strip() for c in seg.split("+") if c.strip()]
        else:
            codes.append(seg)
    return codes


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--data-dir", type=Path, default=Path("data/pediatric"),
                    help="folder holding AttributesDictionary.csv and ECGCode.csv")
    args = ap.parse_args()

    attrs = pd.read_csv(args.data_dir / "AttributesDictionary.csv")
    codes = pd.read_csv(args.data_dir / "ECGCode.csv")
    code_to_text = {str(c).strip(): d for c, d in zip(codes["AHA(Category&Code)"],
                                                      codes["Description"])}

    df = attrs[attrs["Lead"] == 12].reset_index(drop=True)
    df["Disease_desc"] = [
        "; ".join(code_to_text.get(c, c) for c in split_codes(v)) for v in df["AHA_code"]
    ]
    out = args.data_dir / "labels.csv"
    df[["Filename", "Patient_ID", "Disease_desc"]].to_csv(out, index=False)
    print(f"{len(df)} 12-lead recordings from {df['Patient_ID'].nunique()} patients -> {out}")


if __name__ == "__main__":
    main()
