import time
import logging
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd
import wfdb
from tqdm import tqdm

DS_SAMPLING_RATE = 250

RHYTHM_ID_TO_NAME = {
    0: 'undefined',
    1: 'end',
    2: 'noise',
    3: 'normal',
    4: 'afib',
    5: 'aflut'
}

EXCLUDE_FROM_MULTI = {1}  # exclude "end"

MULTI_LABEL_IDS = [lab for lab in RHYTHM_ID_TO_NAME.keys() if lab not in EXCLUDE_FROM_MULTI]
# -> [0,2,3,4,5]

MULTI_LABEL_NAMES = [RHYTHM_ID_TO_NAME[i] for i in MULTI_LABEL_IDS]


def setup_logging(log_dir, name):
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    fmt = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(process)d | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    sh = logging.StreamHandler()
    sh.setLevel(logging.INFO)
    sh.setFormatter(fmt)
    logger.addHandler(sh)

    fh = logging.FileHandler(log_dir / f"{name}.log")
    fh.setLevel(logging.INFO)
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    logger.info(f"Logging to {log_dir / (name + '.log')}")
    return logger


def get_rhythm_durations(indices, labels=None, start=0, end=None):
    if end is None:
        end = indices[-1]
    if start >= end:
        raise ValueError("end must be greater than start")
    start_index = np.searchsorted(indices, start, side='right')
    end_index = np.searchsorted(indices, end, side='left') + 1
    frame_indices = indices[start_index:end_index]
    frame_durations = np.diff(frame_indices[:-1], prepend=start, append=end)
    if labels is None:
        return frame_durations
    frame_labels = labels[start_index:end_index]
    return frame_durations, frame_labels


def sum_durations_by_label(frame_durations: np.ndarray, frame_labels: np.ndarray, label_ids):
    out = {}
    for lab in label_ids:
        out[lab] = int(frame_durations[frame_labels == lab].sum())
    return out


def map_aux_to_rhythm_id(aux_note: str) -> int:
    if aux_note is None:
        return 0
    s = aux_note.strip().upper()
    if "AFIB" in s:
        return 4
    if "AFL" in s:
        return 5
    if s.startswith("(N") or "NSR" in s:
        return 3
    if "NOISE" in s:
        return 2
    if "END" in s:
        return 1
    return 0


def build_rhythm_timeline_from_annotation(ann, sig_len: int):
    samples = np.asarray(ann.sample, dtype=np.int64)
    aux = ann.aux_note
    change_idx = [i for i, a in enumerate(aux) if a and a.strip().startswith("(")]
    if len(change_idx) == 0:
        return np.array([sig_len], dtype=np.int64), np.array([0], dtype=np.int64)

    change_samples = samples[change_idx]
    change_labels = np.array([map_aux_to_rhythm_id(aux[i]) for i in change_idx], dtype=np.int64)

    order = np.argsort(change_samples)
    change_samples = change_samples[order]
    change_labels = change_labels[order]

    ends = np.r_[change_samples[1:], sig_len]
    labels = change_labels

    if change_samples[0] > 0:
        ends = np.r_[change_samples[0], ends]
        labels = np.r_[0, labels]

    return ends.astype(np.int64), labels.astype(np.int64)


def index_records_in_dir(data_dir: Path):
    data_dir = Path(data_dir)
    rec_map = {}
    for hea in data_dir.rglob("*.hea"):
        record = hea.stem
        base = hea.with_suffix("")
        if base.with_suffix(".dat").exists() and base.with_suffix(".atr").exists():
            rec_map[record] = base
    return rec_map


def process_one_record_from_dir(task):
    record = task["record"]
    patient = task["patient"]
    split = task["split"]
    base_path = task["base_path"]
    k = task["k"]
    win_len = task["win_len"]
    seed = task["seed"]
    out_dir = Path(task["out_dir"])

    try:
        rec = wfdb.rdrecord(str(base_path))
        ann = wfdb.rdann(str(base_path), "atr")
    except Exception:
        return {"ok": False, "reason": "wfdb_read_error", "record": record, "split": split}

    if int(rec.fs) != DS_SAMPLING_RATE:
        return {"ok": False, "reason": "fs_mismatch", "record": record, "split": split}

    sig = rec.p_signal
    if sig is None:
        sig = rec.d_signal.astype(np.float32)
    x = sig[:, 0].astype(np.float32) if sig.ndim == 2 else sig.astype(np.float32)

    sig_len = len(x)
    if sig_len < win_len:
        return {"ok": False, "reason": "too_short", "record": record, "split": split}

    rhythm_ends, rhythm_labels = build_rhythm_timeline_from_annotation(ann, sig_len)
    local_rng = np.random.default_rng((abs(hash(record)) + seed) % (2**32))

    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for i in range(k):
        start = int(local_rng.integers(0, sig_len - win_len))
        end = start + win_len

        frame_durs, frame_labs = get_rhythm_durations(rhythm_ends, rhythm_labels, start, end)
        dur_by = sum_durations_by_label(frame_durs, frame_labs, MULTI_LABEL_IDS)

        # one-hot presence
        y_by = {lab: int(dur_by[lab] > 0) for lab in MULTI_LABEL_IDS}

        # optional filename tag of present labels
        present = [str(lab) for lab in MULTI_LABEL_IDS if y_by[lab] == 1]
        ys_tag = "-".join(present) if present else "none"

        window = np.expand_dims(x[start:end], axis=1)  # (T,1)
        fname = f"{record}__w{i:04d}__s{start:09d}__ys{ys_tag}.npy"
        fpath = out_dir / fname
        np.save(fpath, window)

        row = {
            "split": split,
            "patient": patient,
            "record": record,
            "window_index": i,
            "start_sample": start,
            "end_sample": end,
            "window_len": win_len,
            "file": str(fpath),
        }

        for lab in MULTI_LABEL_IDS:
            name = RHYTHM_ID_TO_NAME[lab]
            d = int(dur_by[lab])
            row[f"y_{name}"] = int(d > 0)
            row[f"dur_{name}"] = d
            row[f"frac_{name}"] = float(d) / float(win_len)

        rows.append(row)

    return {"ok": True, "rows": rows, "record": record, "split": split}


def run_extraction(data_dir, splits_dir, out_root, k, window_sec, seed, num_workers, logger, run_tag, log_every=200):
    t0 = time.time()
    data_dir = Path(data_dir)
    out_root = Path(out_root)
    splits_dir = Path(splits_dir)

    rec_map = index_records_in_dir(data_dir)
    logger.info(f"[{run_tag}] Indexed {len(rec_map)} records in extracted dir: {data_dir}")

    win_len = int(window_sec * DS_SAMPLING_RATE)

    splits = {
        "train": splits_dir / "train.csv",
        "val": splits_dir / "val.csv",
        "test": splits_dir / "test.csv",
    }

    tasks = []
    for split_name, csv_path in splits.items():
        if not csv_path.exists():
            logger.info(f"[{run_tag}] Split CSV missing, skipping: {csv_path}")
            continue
        df = pd.read_csv(csv_path)
        keep = df["record"].astype(str).isin(rec_map.keys())
        df2 = df.loc[keep].copy()
        logger.info(f"[{run_tag}][{split_name}] rows_in_csv={len(df)} | rows_in_extracted_dir={len(df2)}")

        for r in df2.itertuples(index=False):
            patient = str(getattr(r, "path"))
            record = str(getattr(r, "record"))
            tasks.append({
                "split": split_name,
                "patient": patient,
                "record": record,
                "base_path": rec_map[record],
                "k": k,
                "win_len": win_len,
                "seed": seed,
                "out_dir": str(out_root / split_name),
            })

    logger.info(f"[{run_tag}] Total tasks(records) to process: {len(tasks)} | workers={num_workers}")
    logger.info(f"[{run_tag}] Multilabel one-hot columns for: {MULTI_LABEL_NAMES} (excluded: {[RHYTHM_ID_TO_NAME[i] for i in EXCLUDE_FROM_MULTI]})")

    counts = {"ok": 0, "wfdb_read_error": 0, "fs_mismatch": 0, "too_short": 0, "other_error": 0}
    manifest_rows = []
    done = 0

    if num_workers == 1:
        for task in tqdm(tasks, desc=f"{run_tag} records"):
            res = process_one_record_from_dir(task)
            done += 1
            if res.get("ok"):
                counts["ok"] += 1
                manifest_rows.extend(res["rows"])
            else:
                reason = res.get("reason", "other_error")
                counts[reason] = counts.get(reason, 0) + 1
            if done % log_every == 0:
                logger.info(f"[{run_tag}] progress {done}/{len(tasks)} ok={counts['ok']} skips={done-counts['ok']}")
    else:
        with ProcessPoolExecutor(max_workers=num_workers) as ex:
            futs = [ex.submit(process_one_record_from_dir, task) for task in tasks]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"{run_tag} records"):
                try:
                    res = fut.result()
                except Exception:
                    counts["other_error"] += 1
                    done += 1
                    continue

                done += 1
                if res.get("ok"):
                    counts["ok"] += 1
                    manifest_rows.extend(res["rows"])
                else:
                    reason = res.get("reason", "other_error")
                    counts[reason] = counts.get(reason, 0) + 1

                if done % log_every == 0:
                    logger.info(f"[{run_tag}] progress {done}/{len(tasks)} ok={counts['ok']} skips={done-counts['ok']}")

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_path = out_root / f"manifest_extracted_{run_tag}.csv"
    manifest_df.to_csv(manifest_path, index=False)

    dt = time.time() - t0
    logger.info(
        f"[{run_tag}] Finished in {dt/60:.2f} min | ok_records={counts['ok']} "
        f"wfdb_err={counts['wfdb_read_error']} fs_mismatch={counts['fs_mismatch']} too_short={counts['too_short']} "
        f"other={counts['other_error']} | windows_saved={len(manifest_df)} | manifest={manifest_path}"
    )


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir", required=True, help="Extracted directory containing .hea/.dat/.atr")
    p.add_argument("--splits_dir", required=True)
    p.add_argument("--out_root", required=True)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--window_sec", type=int, default=10)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--log_dir", default="logs")
    p.add_argument("--run_tag", default="run")
    p.add_argument("--log_every", type=int, default=200)
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    logger = setup_logging(args.log_dir, name=f"extract_from_dir_{args.run_tag}")
    logger.info(f"Args: {vars(args)}")

    run_extraction(
        data_dir=args.data_dir,
        splits_dir=args.splits_dir,
        out_root=args.out_root,
        k=args.k,
        window_sec=args.window_sec,
        seed=args.seed,
        num_workers=args.num_workers,
        logger=logger,
        run_tag=args.run_tag,
        log_every=args.log_every,
    )