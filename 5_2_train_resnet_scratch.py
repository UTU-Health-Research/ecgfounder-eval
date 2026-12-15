import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import sys
import argparse
import logging
import random
import tarfile
import time
import json
from pathlib import Path
import numpy as np
import pandas as pd
from math import gcd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from scipy.signal import resample_poly, medfilt, iirnotch, filtfilt, butter
from sklearn.metrics import roc_auc_score
from tqdm import tqdm


# =============================================================================
# Constants (HOT150 + multilabel outputs)
# =============================================================================
N_CLASSES_HOT = 150
LABEL_PREFIX = "label_"
FILE_COL_DEFAULT = "file"

KEEP_LABEL_IDS = [1, 5, 32]
IDX_TO_NAME = {1: "NSR", 5: "AFIB", 32: "AFL"}
LABELS_3 = [IDX_TO_NAME[i] for i in KEEP_LABEL_IDS]
N_OUT = 3

FS_IN = 250
FS_OUT = 500
SECONDS = 10
T_OUT = FS_OUT * SECONDS  # 5000


# =============================================================================
# Logging
# =============================================================================
def setup_logger(out_dir: str) -> logging.Logger:
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(os.path.join(out_dir, "logging"), exist_ok=True)

    logger = logging.getLogger("resnet1d_1lead_trainval")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    fmt = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    fh = logging.FileHandler(os.path.join(out_dir, "logging", "train.log"), encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except AttributeError:
        pass
    logger.addHandler(ch)
    return logger


# =============================================================================
# Repro
# =============================================================================
def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


# =============================================================================
# Preprocessing
# =============================================================================
def load_npy_as_1lead(path: str) -> np.ndarray:
    x = np.load(path)
    x = np.nan_to_num(x)

    if x.ndim == 1:
        x = x[None, :]
    elif x.ndim == 2:
        if x.shape[0] == 1:
            pass
        elif x.shape[1] == 1:
            x = x.T
        else:
            if x.shape[0] < x.shape[1]:
                x = x[:1, :]
            else:
                x = x[:, :1].T
    else:
        raise ValueError(f"Unexpected npy shape: {x.shape}")

    if x.shape[0] != 1:
        x = x[:1, :]
    return x.astype(np.float32)


def pad_or_crop_signal(x: np.ndarray, target_len: int) -> np.ndarray:
    t = x.shape[1]
    if t > target_len:
        return x[:, :target_len]
    if t < target_len:
        return np.pad(x, ((0, 0), (0, target_len - t)), mode="constant")
    return x


def resample_signal(x: np.ndarray, orig_fs: int, target_fs: int, target_len: int | None = None) -> np.ndarray:
    if orig_fs == target_fs:
        y = x
    else:
        g = gcd(orig_fs, target_fs)
        up = target_fs // g
        down = orig_fs // g
        y = resample_poly(x, up=up, down=down, axis=1)
    if target_len is not None:
        y = pad_or_crop_signal(y, target_len)
    return y.astype(np.float32)


def filter_bandpass(x: np.ndarray, fs: int) -> np.ndarray:
    b, a = iirnotch(60, 30, fs)
    y = filtfilt(b, a, x, axis=1)

    b, a = butter(N=4, Wn=[0.67, 40], btype="bandpass", fs=fs)
    y = filtfilt(b, a, y, axis=1)

    kernel_size = int(0.4 * fs) + 1
    if kernel_size % 2 == 0:
        kernel_size += 1
    baseline = medfilt(y[0], kernel_size=kernel_size)
    return y - baseline[None, :]


def zscore(x: np.ndarray) -> np.ndarray:
    return (x - x.mean()) / (x.std() + 1e-8)


def preprocess(path: str) -> np.ndarray:
    x = load_npy_as_1lead(path)
    x = filter_bandpass(x, FS_IN)
    x = resample_signal(x, FS_IN, FS_OUT, target_len=T_OUT)
    x = zscore(x)
    return x  # (1, 5000)


# =============================================================================
# Tar extraction to TMPDIR
# =============================================================================
def extract_tar(tar_path: str, tmpdir: str, tag: str) -> Path:
    tmpdir = Path(tmpdir)
    out = tmpdir / "extracted" / tag
    out.mkdir(parents=True, exist_ok=True)

    def safe_extractall(tf: tarfile.TarFile, path: Path):
        try:
            tf.extractall(path=path, filter="data")
        except TypeError:
            tf.extractall(path=path)

    with tarfile.open(tar_path, "r:*") as tf:
        safe_extractall(tf, out)

    for split in ["train", "val"]:
        if (out / split).is_dir() and any((out / split).glob("*.npy")):
            return out / split

    top_dirs = [p for p in out.iterdir() if p.is_dir()]
    if len(top_dirs) == 1 and any(top_dirs[0].glob("*.npy")):
        return top_dirs[0]

    return out


# =============================================================================
# Manifest reading (HOT150 + file col)
# =============================================================================
def resolve_file_path(csv_value: str, segments_root: str) -> str | None:
    p = str(csv_value).strip()
    if not p:
        return None

    if os.path.isabs(p) and os.path.isfile(p):
        return os.path.abspath(p)

    root = os.path.abspath(segments_root)

    cand1 = os.path.join(root, p)
    if os.path.isfile(cand1):
        return os.path.abspath(cand1)

    cand2 = os.path.join(root, os.path.basename(p))
    if os.path.isfile(cand2):
        return os.path.abspath(cand2)

    return None


def read_manifest_hot150(csv_path: str, file_col: str, segments_root: str, out_dir: str, logger: logging.Logger) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    need = [file_col] + [f"{LABEL_PREFIX}{i}" for i in range(N_CLASSES_HOT)]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise ValueError(f"{csv_path} missing required columns (first 20): {missing[:20]}")

    logger.info(f"Rows in {os.path.basename(csv_path)}: {len(df)}")

    df = df.copy()
    df[file_col] = df[file_col].astype(str).str.strip()
    df["abs_path"] = [resolve_file_path(p, segments_root=segments_root) for p in df[file_col].tolist()]

    missing_mask = df["abs_path"].isna()
    if missing_mask.any():
        out_missing = os.path.join(out_dir, f"{Path(csv_path).stem}_missing_segments.csv")
        df.loc[missing_mask].to_csv(out_missing, index=False)
        logger.warning(f"{int(missing_mask.sum())} rows missing npy under segments_root; dropped. Saved -> {out_missing}")

    df = df.loc[~missing_mask].copy()
    if df.empty:
        raise RuntimeError(f"{csv_path}: no existing .npy files found after resolving paths.")

    df = df.drop_duplicates(subset=["abs_path"], keep="first").reset_index(drop=True)
    logger.info(f"Rows remaining for use: {len(df)}")

    for lid in KEEP_LABEL_IDS:
        col = f"{LABEL_PREFIX}{lid}"
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int).clip(0, 1)

    return df


# =============================================================================
# Dataset
# =============================================================================
class SegDataset(Dataset):
    def __init__(self, df: pd.DataFrame, name: str, logger: logging.Logger):
        self.df = df.reset_index(drop=True).copy()
        pos = {IDX_TO_NAME[lid]: int(self.df[f"{LABEL_PREFIX}{lid}"].sum()) for lid in KEEP_LABEL_IDS}
        logger.info(f"{name}: rows={len(self.df)} pos={pos}")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        r = self.df.iloc[idx]
        x = preprocess(r["abs_path"])  # (1, 5000)
        y = np.array([r[f"{LABEL_PREFIX}{lid}"] for lid in KEEP_LABEL_IDS], dtype=np.float32)  # (3,)
        return torch.from_numpy(x).float(), torch.from_numpy(y).float()


# =============================================================================
# Model (ResNet1D)
# =============================================================================
class SELayer(nn.Module):
    def __init__(self, channel: int, reduction: int = 16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Sequential(
            nn.Linear(channel, max(1, channel // reduction), bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(max(1, channel // reduction), channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1)
        return x * y.expand_as(x)


def conv7x1(in_p, out_p, stride=1):
    return nn.Conv1d(in_p, out_p, kernel_size=7, stride=stride, padding=3, bias=False)


def conv1x1(in_p, out_p, stride=1):
    return nn.Conv1d(in_p, out_p, kernel_size=1, stride=stride, bias=False)


class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1      = conv7x1(inplanes, planes, stride)
        self.bn1        = nn.BatchNorm1d(planes)
        self.relu       = nn.ReLU(inplace=True)
        self.dropout    = nn.Dropout(p=0.2)
        self.conv2      = conv7x1(planes, planes)
        self.bn2        = nn.BatchNorm1d(planes)
        self.se         = SELayer(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.se(self.bn2(self.conv2(out)))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet1D(nn.Module):
    def __init__(self, in_channel: int = 1, n_classes: int = 3, channels=(64,128,256,512)):
        super().__init__()
        ch = list(channels)
        self.inplanes = ch[0]

        self.conv1   = nn.Conv1d(in_channel, ch[0], kernel_size=15, stride=2, padding=7, bias=False)
        self.bn1     = nn.BatchNorm1d(ch[0])
        self.relu    = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(BasicBlock, ch[0], blocks=2)
        self.layer2 = self._make_layer(BasicBlock, ch[1], blocks=2, stride=2)
        self.layer3 = self._make_layer(BasicBlock, ch[2], blocks=2, stride=2)
        self.layer4 = self._make_layer(BasicBlock, ch[3], blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc      = nn.Linear(ch[3] * BasicBlock.expansion, n_classes)

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                conv1x1(self.inplanes, planes * block.expansion, stride),
                nn.BatchNorm1d(planes * block.expansion),
            )
        layers = [block(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        x = self.avgpool(x).view(x.size(0), -1)
        return self.fc(x)


# =============================================================================
# Early stopping + metrics
# =============================================================================
class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4, logger: logging.Logger | None = None):
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.logger = logger

    def __call__(self, score: float) -> bool:
        if self.best_score is None:
            self.best_score = score
            return False
        improvement = score - self.best_score
        if improvement >= self.min_delta:
            self.best_score = score
            self.counter = 0
        else:
            self.counter += 1
            if self.logger:
                self.logger.info(
                    f"EarlyStopping: no improvement {self.counter}/{self.patience} "
                    f"(best={self.best_score:.4f}, current={score:.4f}, delta={improvement:+.4f})"
                )
            if self.counter >= self.patience:
                return True
        return False


def compute_macro_auroc(all_gt: np.ndarray, all_pred: np.ndarray, n_classes: int):
    scores = []
    for i in range(n_classes):
        if len(np.unique(all_gt[:, i])) > 1:
            scores.append(roc_auc_score(all_gt[:, i], all_pred[:, i]))
    return (float(np.mean(scores)) if scores else 0.0), len(scores)


def format_eta(seconds: float) -> str:
    seconds = int(max(0, seconds))
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:d}h{m:02d}m{s:02d}s"
    return f"{m:d}m{s:02d}s"


# =============================================================================
# Train / Infer
# =============================================================================
def train_one_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0.0
    for x, y in tqdm(loader, desc="Train", leave=False):
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()
        loss = criterion(model(x), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    return total_loss / max(len(loader), 1)


@torch.no_grad()
def infer_collect(model, loader, device):
    model.eval()
    all_gt, all_pred = [], []
    for x, y in tqdm(loader, desc="Infer", leave=False):
        x = x.to(device)
        probs = torch.sigmoid(model(x)).cpu().numpy()
        all_pred.append(probs)
        all_gt.append(y.numpy())
    return np.concatenate(all_gt), np.concatenate(all_pred)


# =============================================================================
# Main (train+val only)
# =============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--val_csv", required=True)
    ap.add_argument("--train_tar", required=True)
    ap.add_argument("--val_tar", required=True)

    ap.add_argument("--file_col", default=FILE_COL_DEFAULT)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--gpu_id", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=4)

    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-5)

    ap.add_argument("--early_stop_lr", type=float, default=1e-5)
    ap.add_argument("--early_stop_patience", type=int, default=10)
    ap.add_argument("--early_stop_min_delta", type=float, default=1e-4)

    ap.add_argument("--scheduler_patience", type=int, default=3)
    ap.add_argument("--scheduler_factor", type=float, default=0.1)

    ap.add_argument("--seed", type=int, default=2025)
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    logger = setup_logger(args.out_dir)
    seed_everything(args.seed)

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    logger.info(f"Train/Val only | Labels: {LABELS_3} (ids {KEEP_LABEL_IDS})")

    tmpdir = os.environ.get("TMPDIR", "/tmp")
    logger.info(f"TMPDIR={tmpdir}")

    t_extract0 = time.time()
    train_root = extract_tar(args.train_tar, tmpdir, "train")
    val_root   = extract_tar(args.val_tar,   tmpdir, "val")
    logger.info(f"Extract time: {(time.time()-t_extract0)/60:.2f} min")
    logger.info(f"train_root={train_root}")
    logger.info(f"val_root  ={val_root}")

    train_df = read_manifest_hot150(args.train_csv, args.file_col, str(train_root), args.out_dir, logger)
    val_df   = read_manifest_hot150(args.val_csv,   args.file_col, str(val_root),   args.out_dir, logger)

    train_ds = SegDataset(train_df, "TRAIN", logger)
    val_ds   = SegDataset(val_df,   "VAL",   logger)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=args.num_workers, pin_memory=True)
    val_loader   = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=args.num_workers, pin_memory=True)

    model = ResNet1D(in_channel=1, n_classes=N_OUT).to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=args.scheduler_patience, factor=args.scheduler_factor, mode="max"
    )
    criterion = nn.BCEWithLogitsLoss()
    early_stopping = EarlyStopping(args.early_stop_patience, args.early_stop_min_delta, logger)

    # ---- Generic checkpointing: best.pth + last.pth (with best epoch logging) ----
    best_ckpt_path = os.path.join(args.out_dir, "best.pth")
    last_ckpt_path = os.path.join(args.out_dir, "last.pth")
    best_meta_path = os.path.join(args.out_dir, "best_meta.json")

    best_val_auroc = -1.0
    best_epoch = -1

    epoch_times = []
    global_t0 = time.time()

    for epoch in range(args.epochs):
        ep_t0 = time.time()
        logger.info(f"\nEpoch {epoch+1}/{args.epochs}")

        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device)
        logger.info(f"Train Loss: {train_loss:.4f}")

        val_gt, val_pred = infer_collect(model, val_loader, device)
        val_macro, valid_cnt = compute_macro_auroc(val_gt, val_pred, n_classes=N_OUT)
        logger.info(f"Val Macro AUROC: {val_macro:.4f} | Valid labels: {valid_cnt}/{N_OUT}")

        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_macro)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr != cur_lr:
            logger.info(f"LR reduced: {cur_lr:.6f} -> {new_lr:.6f}")

        # ---- Save last.pth every epoch ----
        torch.save(
            {
                "epoch": epoch + 1,
                "state_dict": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "val_auroc": float(val_macro),
                "config": vars(args),
                "labels": LABELS_3,
                "keep_label_ids": KEEP_LABEL_IDS,
            },
            last_ckpt_path,
        )

        # ---- Save best.pth when metric improves ----
        if val_macro > best_val_auroc:
            best_val_auroc = float(val_macro)
            best_epoch = int(epoch + 1)

            torch.save(
                {
                    "epoch": best_epoch,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "val_auroc": best_val_auroc,
                    "config": vars(args),
                    "labels": LABELS_3,
                    "keep_label_ids": KEEP_LABEL_IDS,
                },
                best_ckpt_path,
            )

            with open(best_meta_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "best_epoch": best_epoch,
                        "best_val_macro_auroc": best_val_auroc,
                        "best_checkpoint": best_ckpt_path,
                    },
                    f,
                    indent=2,
                )

            logger.info(f"[SAVED] best.pth updated | best_epoch={best_epoch} | best_val_macro_auroc={best_val_auroc:.4f}")

        ep_dt = time.time() - ep_t0
        epoch_times.append(ep_dt)
        avg_ep = float(np.mean(epoch_times))
        remaining = (args.epochs - (epoch + 1)) * avg_ep
        elapsed = time.time() - global_t0
        logger.info(
            f"Epoch {epoch+1} duration: {ep_dt:.1f}s | avg: {avg_ep:.1f}s | "
            f"elapsed: {format_eta(elapsed)} | ETA: {format_eta(remaining)}"
        )

        if optimizer.param_groups[0]["lr"] < args.early_stop_lr:
            logger.info(f"LR floor reached (< {args.early_stop_lr:.2e}) — stopping.")
            break
        if early_stopping(val_macro):
            logger.info("Early stopping triggered.")
            break

    logger.info(f"Training complete | Best Val Macro AUROC: {best_val_auroc:.4f} @ epoch {best_epoch}")
    logger.info(f"Best checkpoint: {best_ckpt_path}")
    logger.info(f"Last checkpoint: {last_ckpt_path}")


if __name__ == "__main__":
    main()