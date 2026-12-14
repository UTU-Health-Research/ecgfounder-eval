"""
Cut VitalDB intraoperative ECG into labelled 10 s windows.

Annotations come from the PhysioNet "VitalDB Arrhythmia Database"
(metadata.csv + Annotation_Files/). Waveforms (SNUADC/ECG_II and ECG_V5,
500 Hz) are downloaded per case with the `vitaldb` package.

Each case's annotated interval is tiled with non-overlapping 10 s windows:
  * a window containing any Noise / Unclassifiable beats is dropped;
  * a window containing any beat flagged bad_signal_quality is dropped;
  * otherwise its label is the non-sinus rhythm covering most of the window,
    or N if only normal sinus rhythm is present.

    python vitaldb/build_windows.py --ann-root data/vitaldb/physionet

Writes data/vitaldb/windows/<case>/<case>_wNNNNN.npz (ecg: (2, 5000) float32)
and data/vitaldb/windows.csv (one row per window).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import vitaldb

FS = 500
WINDOW_SEC = 10.0
WINDOW_SAMPLES = int(WINDOW_SEC * FS)
TRACKS = ["SNUADC/ECG_II", "SNUADC/ECG_V5"]
DISCARD = {"Noise", "Unclassifiable"}
# The PhysioNet release spells out three rhythm names; the experiments use the codes.
RENAME = {"Patterned Ventricular Ectopy": "SR-mPVC-BT",
          "Patterned Atrial Ectopy": "SR-mPAC-BT",
          "WAP/MAT": "MAT"}


def load_annotation(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["rhythm_label"] = df["rhythm_label"].replace(RENAME)
    if "bad_signal_quality" in df.columns:
        df["bad_signal_quality"] = df["bad_signal_quality"].map(
            lambda x: str(x).strip().lower() in ("true", "1", "yes"))
    else:
        df["bad_signal_quality"] = False
    return df


def rhythm_regions(ann: pd.DataFrame) -> list:
    """Consecutive beats with the same rhythm label -> one region."""
    df = ann.dropna(subset=["rhythm_label"]).sort_values("time_second").copy()
    if df.empty:
        return []
    df["block"] = (df["rhythm_label"] != df["rhythm_label"].shift()).cumsum()
    return [{"label": g["rhythm_label"].iloc[0],
             "t_start": float(g["time_second"].min()),
             "t_end": float(g["time_second"].max())}
            for _, g in df.groupby("block", sort=True)]


def coverage(w_start, w_end, regions) -> dict:
    """Seconds of each rhythm inside [w_start, w_end); a region lasts until the next one starts."""
    cov = {}
    for i, reg in enumerate(regions):
        reg_end = regions[i + 1]["t_start"] if i + 1 < len(regions) else reg["t_end"]
        overlap = min(w_end, reg_end) - max(w_start, reg["t_start"])
        if overlap > 0:
            cov[reg["label"]] = cov.get(reg["label"], 0.0) + overlap
    return cov


def window_label(cov: dict):
    if any(lbl in DISCARD for lbl in cov):
        return None
    disease = {lbl: s for lbl, s in cov.items() if lbl not in ("N", *DISCARD)}
    return max(disease, key=disease.get) if disease else "N"


def process_case(case_id, start, end, ann_path, out_dir) -> list:
    ann = load_annotation(ann_path)
    ann = ann[(ann["time_second"] >= start) & (ann["time_second"] <= end)].reset_index(drop=True)
    regions = rhythm_regions(ann)
    if not regions:
        return []

    ecg = vitaldb.load_case(int(case_id), TRACKS, interval=1 / FS).astype(np.float32)
    t = np.arange(ecg.shape[0], dtype=np.float64) / FS
    keep = (t >= start) & (t <= end)
    ecg, t = ecg[keep], t[keep]

    rows, idx, w_start = [], 0, start
    while w_start + WINDOW_SEC <= end:
        w_end = w_start + WINDOW_SEC
        cov = coverage(w_start, w_end, regions)
        in_win = (ann["time_second"] >= w_start) & (ann["time_second"] < w_end)
        label = window_label(cov) if cov else None
        if label is not None and not ann.loc[in_win, "bad_signal_quality"].any():
            chunk = ecg[(t >= w_start) & (t < w_end)].T
            if chunk.shape[1] < WINDOW_SAMPLES:
                chunk = np.pad(chunk, ((0, 0), (0, WINDOW_SAMPLES - chunk.shape[1])))
            rel = Path("windows") / str(case_id) / f"{case_id}_w{idx:05d}.npz"
            (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(out_dir / rel, ecg=chunk[:, :WINDOW_SAMPLES].astype(np.float32))
            rows.append({"window_id": f"{case_id}_w{idx:05d}", "case_id": case_id,
                         "t_start_sec": round(w_start, 6), "label": label,
                         "path": rel.as_posix()})
            idx += 1
        w_start += WINDOW_SEC
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ann-root", type=Path, default=Path("data/vitaldb/physionet"),
                    help="folder with metadata.csv and Annotation_Files/")
    ap.add_argument("--out-dir", type=Path, default=Path("data/vitaldb"))
    ap.add_argument("--case-ids", type=int, nargs="*", help="only these cases (for testing)")
    args = ap.parse_args()

    meta = pd.read_csv(args.ann_root / "metadata.csv")
    if args.case_ids:
        meta = meta[meta["case_id"].isin(args.case_ids)]

    rows, failed = [], []
    for i, r in enumerate(meta.itertuples(), 1):
        try:
            new = process_case(r.case_id, float(r.analysis_start_time_sec),
                               float(r.analysis_end_time_sec),
                               args.ann_root / "Annotation_Files" / f"Annotation_file_{r.case_id}.csv",
                               args.out_dir)
            rows += new
            print(f"[{i}/{len(meta)}] case {r.case_id}: {len(new)} windows")
        except Exception as exc:
            failed.append(r.case_id)
            print(f"[{i}/{len(meta)}] case {r.case_id}: FAILED ({exc})")

    df = pd.DataFrame(rows)
    df.to_csv(args.out_dir / "windows.csv", index=False)
    print(f"\n{len(df)} windows -> {args.out_dir / 'windows.csv'}")
    if len(df):
        print(df["label"].value_counts().to_string())
    if failed:
        print(f"failed cases: {failed}")
        sys.exit(1)


if __name__ == "__main__":
    main()
