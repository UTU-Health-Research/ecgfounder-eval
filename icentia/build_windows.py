"""
Cut Icentia11k recordings into labelled 10 s windows, split by patient.

Ten windows are drawn at random positions in each recording (about 70 min,
250 Hz). A window is positive for every rhythm that occurs in it: normal sinus
rhythm (NSR), atrial fibrillation (AFIB) or atrial flutter (AFL). Windows with
none of the three are dropped.

    python icentia/build_windows.py --root path/to/icentia11k-continuous-ecg/1.0

The dataset is large, so it can be processed one part at a time
(--parts p00 p01 ...); the split does not depend on which parts are present.

Writes data/icentia/windows_<part>.csv (one row per window) and
data/icentia/windows/<patient>.npy ((n_windows, 2500) float32).
"""
import argparse
import zlib
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

FS = 250
WINDOW = 10 * FS
WINDOWS_PER_RECORD = 10
N_PATIENTS = 11000           # p00000 ... p10999
CLASSES = ["NSR", "AFIB", "AFL"]
SEED = 42


def patient_split(seed=SEED) -> dict:
    """Patient -> train / val / test (80/10/10)."""
    patients = np.array([f"p{i:05d}" for i in range(N_PATIENTS)], dtype=object)
    np.random.default_rng(seed).shuffle(patients)
    a, b = round(0.8 * N_PATIENTS), round(0.9 * N_PATIENTS)
    return {p: "train" if i < a else "val" if i < b else "test" for i, p in enumerate(patients)}


def rhythm_class(note: str):
    note = note.upper()
    if "AFIB" in note:
        return "AFIB"
    if "AFL" in note:
        return "AFL"
    if note.startswith("(N"):
        return "NSR"
    return None


def rhythm_regions(ann, sig_len) -> list:
    """(start, end, class) per rhythm annotation. A rhythm lasts until the next
    one starts; the end markers ")" are not used."""
    marks = [(int(s), rhythm_class(a.strip())) for s, a in zip(ann.sample, ann.aux_note)
             if a and a.strip().startswith("(")]
    marks.sort(key=lambda m: m[0])
    ends = [s for s, _ in marks[1:]] + [sig_len]
    return [(s, e, c) for (s, c), e in zip(marks, ends)]


def process_patient(folder: Path, split: str, out_dir: Path, seed: int) -> list:
    rows, windows = [], []
    for hea in sorted(folder.glob("*.hea")):
        record = str(hea.with_suffix(""))
        try:
            ecg = wfdb.rdrecord(record).p_signal[:, 0].astype(np.float32)
            regions = rhythm_regions(wfdb.rdann(record, "atr"), len(ecg))
        except Exception as exc:
            print(f"[warn] skipped {hea.stem}: {exc}")
            continue
        if len(ecg) <= WINDOW:
            continue
        rng = np.random.default_rng(zlib.crc32(hea.stem.encode()) + seed)
        for _ in range(WINDOWS_PER_RECORD):
            start = int(rng.integers(0, len(ecg) - WINDOW))
            end = start + WINDOW
            present = {c for s, e, c in regions if min(e, end) > max(s, start)}
            labels = {c: int(c in present) for c in CLASSES}
            if not any(labels.values()):
                continue
            rows.append({"split": split, "patient": folder.name, "record": hea.stem,
                         "start": start, "row": len(windows), **labels})
            windows.append(ecg[start:end])
    if windows:
        np.save(out_dir / "windows" / f"{folder.name}.npy", np.stack(windows))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", type=Path, required=True, help="folder that contains p00/ ... p10/")
    ap.add_argument("--out-dir", type=Path, default=Path("data/icentia"))
    ap.add_argument("--parts", nargs="+", help="only these parts, e.g. p00 p01 (default: all present)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    (args.out_dir / "windows").mkdir(parents=True, exist_ok=True)
    split = patient_split(args.seed)
    parts = args.parts or sorted(p.name for p in args.root.glob("p[0-9][0-9]") if p.is_dir())
    if not parts:
        ap.error(f"no p00/ ... p10/ folders in {args.root}")
    with ProcessPoolExecutor(args.workers) as pool:
        for part in parts:
            folders = sorted(p for p in (args.root / part).iterdir() if p.name in split)
            job = partial(process_patient, out_dir=args.out_dir, seed=args.seed)
            results = pool.map(job, folders, [split[p.name] for p in folders])
            rows = [r for res in tqdm(results, total=len(folders), desc=part) for r in res]
            df = pd.DataFrame(rows, columns=["split", "patient", "record", "start", "row", *CLASSES])
            df.to_csv(args.out_dir / f"windows_{part}.csv", index=False)
            print(f"{part}: {len(df)} windows  {df[CLASSES].sum().to_dict()}")


if __name__ == "__main__":
    main()
