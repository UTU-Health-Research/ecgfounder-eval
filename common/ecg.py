"""
Signal handling, data loading, inference and metrics shared by the experiments.

Pediatric and CinC use the clip and patch datasets below. Training draws one random 10 s clip per recording per epoch. Evaluation covers
the whole recording with overlapping 10 s patches (overlap 256 samples, plus a
last patch anchored at the end) and averages the sigmoid outputs.
"""
import random

import numpy as np
import pandas as pd
import torch
from scipy.signal import butter, filtfilt, iirnotch, medfilt
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset
from tqdm import tqdm

SEG_LEN = 5000      # 10 s at 500 Hz
OVERLAP = 256       # samples shared by consecutive evaluation patches


def set_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def z_score(signal: np.ndarray) -> np.ndarray:
    """Per-recording z-score over all leads. signal: (leads, T)."""
    return (signal - np.mean(signal)) / (np.std(signal) + 1e-8)


def filter_ecg(sig: np.ndarray, fs: int, notch_hz: float) -> np.ndarray:
    """Notch, 0.67-40 Hz band-pass, then subtraction of a 0.4 s running median
    (baseline wander). sig: (leads, T). Same filter as the ECGFounder repository
    (MIT, Copyright (c) 2025 PKUDigitalHealth), used for EchoNext and Icentia11k."""
    kernel = int(0.4 * fs) + 1
    kernel += kernel % 2 == 0
    notch = iirnotch(notch_hz, 30, fs)
    band = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=fs)
    out = np.zeros_like(sig)
    for c in range(sig.shape[0]):
        out[c] = filtfilt(*notch, sig[c])
        out[c] = filtfilt(*band, out[c])
    return out - np.stack([medfilt(lead, kernel_size=kernel) for lead in out])


def random_clip(signal: np.ndarray, clip_len: int, rng: np.random.Generator) -> np.ndarray:
    """Random contiguous window of clip_len samples; zero-pads short signals."""
    T = signal.shape[1]
    if T >= clip_len:
        start = int(rng.integers(0, T - clip_len + 1))
        return signal[:, start:start + clip_len]
    pad = np.zeros((signal.shape[0], clip_len - T), dtype=signal.dtype)
    return np.concatenate([signal, pad], axis=-1)


def extract_patches(signal: np.ndarray, seg_len: int = SEG_LEN,
                    overlap: int = OVERLAP) -> np.ndarray:
    """(leads, T) -> (P, leads, seg_len) overlapping patches covering the signal."""
    n_leads, T = signal.shape
    if T < seg_len:
        pad = np.zeros((n_leads, seg_len - T), dtype=signal.dtype)
        return np.concatenate([signal, pad], axis=-1)[np.newaxis]
    starts = list(range(0, T - seg_len + 1, seg_len - overlap))
    if starts[-1] != T - seg_len:
        starts.append(T - seg_len)
    return np.stack([signal[:, s:s + seg_len] for s in starts], axis=0)


class ClipDataset(Dataset):
    """Training set: a fresh random 10 s clip of each recording on every access.

    load_fn(key) must return the raw signal as (leads, T).
    """

    def __init__(self, keys, labels, load_fn, n_leads=12, seed=None):
        self.keys = list(keys)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.load_fn = load_fn
        self.n_leads = n_leads
        self.rng = np.random.default_rng(seed)

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        try:
            clip = random_clip(z_score(self.load_fn(self.keys[i])), SEG_LEN, self.rng)
        except Exception as exc:  # unreadable file: train on zeros, as the original code did
            print(f"[warn] failed to load {self.keys[i]}: {exc}")
            clip = np.zeros((self.n_leads, SEG_LEN))
        return torch.from_numpy(clip.astype(np.float32)), torch.from_numpy(self.labels[i])


class PatchDataset(Dataset):
    """Evaluation set: all overlapping patches of one recording per item."""

    def __init__(self, keys, labels, load_fn, n_leads=12):
        self.keys = list(keys)
        self.labels = np.asarray(labels, dtype=np.float32)
        self.load_fn = load_fn
        self.n_leads = n_leads

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, i):
        try:
            sig = z_score(self.load_fn(self.keys[i]))
        except Exception as exc:
            print(f"[warn] failed to load {self.keys[i]}: {exc}")
            sig = np.zeros((self.n_leads, SEG_LEN))
        patches = extract_patches(sig)
        return torch.from_numpy(patches.astype(np.float32)), torch.from_numpy(self.labels[i])


@torch.no_grad()
def predict_patches(model, dataset: PatchDataset, device, desc="eval"):
    """Mean sigmoid output over the patches of each recording -> (gt, pred)."""
    model.eval()
    gts, preds = [], []
    for i in tqdm(range(len(dataset)), desc=desc, leave=False):
        patches, label = dataset[i]
        probs = torch.sigmoid(model(patches.to(device))).cpu().numpy()
        preds.append(probs.mean(axis=0))
        gts.append(label.numpy())
    return np.stack(gts), np.stack(preds)


def macro_auroc(gt: np.ndarray, pred: np.ndarray) -> float:
    """Mean AUROC over the columns that contain both classes."""
    scores = [roc_auc_score(gt[:, j], pred[:, j])
              for j in range(gt.shape[1]) if len(np.unique(gt[:, j])) > 1]
    return float(np.mean(scores)) if scores else 0.0


def per_label_auroc(gt, pred, names, subsets=None) -> pd.DataFrame:
    """One row per label: n_pos, n_neg and AUROC (NaN if a class is absent)."""
    rows = []
    for j, name in enumerate(names):
        y = gt[:, j]
        auc = roc_auc_score(y, pred[:, j]) if len(np.unique(y)) > 1 else np.nan
        row = {"label": name, "n_pos": int(y.sum()), "n_neg": int(len(y) - y.sum()),
               "auroc": auc}
        if subsets is not None:
            row["subset"] = subsets[j]
        rows.append(row)
    return pd.DataFrame(rows)


def load_backbone(model, ckpt_path, device="cpu") -> dict:
    """Load an ECGFounder checkpoint, skipping tensors whose shape differs
    (the classifier head when the number of classes changes).

    Returns the full checkpoint state dict so callers can reuse the head rows.
    """
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    state = ckpt.get("state_dict", ckpt)
    own = model.state_dict()
    own.update({k: v for k, v in state.items() if k in own and v.shape == own[k].shape})
    model.load_state_dict(own)
    return state
