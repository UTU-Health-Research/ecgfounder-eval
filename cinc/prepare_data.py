"""
Build one CSV per dataset from the PhysioNet/CinC Challenge 2021 training data.

Reads the WFDB headers (.hea) only. Keeps adults (age >= 18) with sex recorded
as Male or Female and at least one of the 17 study labels.

    python cinc/prepare_data.py --root path/to/challenge-2021/1.0.3/training

<root> is the 'training' folder of challenge-2021/1.0.3. Writes
data/cinc/{Chapman,CPSC,G12EC,PTB}.csv with columns
path, age, sex, fs, n_samples and one 0/1 column per label.
"""
import argparse
from pathlib import Path

import pandas as pd

DATASETS = {
    "Chapman": ["chapman_shaoxing", "ningbo"],
    "CPSC":    ["cpsc_2018", "cpsc_2018_extra"],
    "G12EC":   ["georgia"],
    "PTB":     ["ptb", "ptb-xl"],
}

# SNOMED-CT code -> label (column order used everywhere)
LABELS = {
    "270492004": "1st degree av block",
    "164889003": "atrial fibrillation",
    "164890007": "atrial flutter",
    "713426002": "incomplete right bundle branch block",
    "445118002": "left anterior fascicular block",
    "39732003":  "left axis deviation",
    "164909002": "left bundle branch block",
    "251146004": "low qrs voltages",
    "284470004": "premature atrial contraction",
    "47665007":  "right axis deviation",
    "59118001":  "right bundle branch block",
    "427393009": "sinus arrhythmia",
    "426177001": "sinus bradycardia",
    "427084000": "sinus tachycardia",
    "164934002": "t wave abnormal",
    "59931005":  "t wave inversion",
    "426783006": "sinus rhythm",
}
# Equivalent codes counted as the same label (Challenge 2021 scoring convention).
ALIASES = {"164947007": "270492004"}   # prolonged PR interval -> 1st degree AV block


def read_header(hea: Path) -> dict:
    lines = hea.read_text().splitlines()
    first = lines[0].split()
    info = {"fs": int(first[2]), "n_samples": int(first[3])}
    for line in lines[1:]:
        if line.startswith("#") and ":" in line:
            key, val = line[1:].split(":", 1)
            info[key.strip().lower()] = val.strip()
    return info


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, default=Path("data/cinc/training"))
    ap.add_argument("--out-dir", type=Path, default=Path("data/cinc"))
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for name, folders in DATASETS.items():
        rows = []
        for folder in folders:
            for hea in sorted((args.root / folder).rglob("*.hea")):
                h = read_header(hea)
                try:
                    age = float(h.get("age", ""))
                except ValueError:
                    continue
                if not age >= 18 or h.get("sex") not in ("Male", "Female"):   # also drops NaN
                    continue
                codes = {ALIASES.get(c.strip(), c.strip()) for c in h.get("dx", "").split(",")}
                row = {c: int(c in codes) for c in LABELS}
                if not any(row.values()):
                    continue
                rows.append({"path": str(hea.with_suffix(".mat")), "age": age,
                             "sex": h["sex"], "fs": h["fs"], "n_samples": h["n_samples"],
                             **row})
        df = pd.DataFrame(rows)
        df.to_csv(args.out_dir / f"{name}.csv", index=False)
        print(f"{name:8s} {len(df):6d} adult recordings")


if __name__ == "__main__":
    main()
