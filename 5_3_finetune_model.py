#!/usr/bin/env python3
import os
import time
import json
import argparse
import random
from pathlib import Path
from math import gcd

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader

from scipy.signal import resample_poly, medfilt, iirnotch, filtfilt, butter

from net1d import Net1D


FM_INDICES_IN_150 = [1, 5, 32]
LABEL_PREFIX = "label_"
FILE_COL_DEFAULT = "file"

FS_IN = 250
FS_OUT = 500
SECONDS = 10
T_OUT = FS_OUT * SECONDS


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = False
    torch.backends.cudnn.benchmark = True


def extract_tar(tar_path: str, tmpdir: str, tag: str) -> Path:
    tar_path = str(tar_path)
    out_root = Path(tmpdir) / f"finetune_extract_{tag}_{int(time.time())}"
    out_root.mkdir(parents=True, exist_ok=True)

    cmd = f'tar -xf "{tar_path}" -C "{out_root}"'
    rc = os.system(cmd)
    if rc != 0:
        raise RuntimeError(f"Extraction failed (rc={rc}): {cmd}")

    if (out_root / tag).is_dir():
        return out_root / tag
    return out_root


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
    return x


class ManifestDataset(Dataset):
    def __init__(self, df: pd.DataFrame, segments_root: str, fm_indices: list[int], file_col: str):
        if file_col not in df.columns:
            raise ValueError(f"Manifest must have a '{file_col}' column")

        for i in fm_indices:
            col = f"{LABEL_PREFIX}{i}"
            if col not in df.columns:
                raise ValueError(f"Manifest missing required column: {col}")

        self.df = df.copy().reset_index(drop=True)
        self.fm_indices = fm_indices
        self.keep_cols = [f"{LABEL_PREFIX}{i}" for i in fm_indices]
        self.segments_root = Path(segments_root)
        self.file_col = file_col

        files = self.df[self.file_col].astype(str).tolist()
        abs_paths = []
        keep_mask = []
        for f in files:
            f = f.strip()
            p1 = self.segments_root / f
            p2 = self.segments_root / Path(f).name
            if p1.is_file():
                abs_paths.append(str(p1))
                keep_mask.append(True)
            elif p2.is_file():
                abs_paths.append(str(p2))
                keep_mask.append(True)
            else:
                abs_paths.append("")
                keep_mask.append(False)

        dropped = int((~np.array(keep_mask)).sum())
        if dropped:
            print(f"[dataset] Dropping {dropped} rows with missing npy under {self.segments_root}")

        self.df = self.df.loc[keep_mask].copy().reset_index(drop=True)
        self.df["abs_path"] = [p for p, k in zip(abs_paths, keep_mask) if k]
        print(f"[dataset] Loaded {len(self.df)} rows from manifest")

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        x = preprocess(row["abs_path"])
        y = row[self.keep_cols].to_numpy(dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(y)


def read_manifest(manifest_csv: str) -> pd.DataFrame:
    return pd.read_csv(manifest_csv)


def load_pretrained_backbone(model: nn.Module, ckpt_path: str) -> dict:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    pretrained_sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

    model_sd = model.state_dict()
    compatible = {k: v for k, v in pretrained_sd.items() if k in model_sd and v.shape == model_sd[k].shape}
    model_sd.update(compatible)
    model.load_state_dict(model_sd, strict=True)
    print(f"[load] Loaded {len(compatible)} tensors from pretrained (compatible shapes).")
    return pretrained_sd


def init_shared_head_from_pretrained(model: nn.Module, pretrained_sd: dict, fm_indices: list[int]) -> None:
    w = pretrained_sd["dense.weight"]
    b = pretrained_sd["dense.bias"]
    with torch.no_grad():
        for new_pos, fm_idx in enumerate(fm_indices):
            model.dense.weight[new_pos, :] = w[fm_idx, :]
            model.dense.bias[new_pos] = b[fm_idx]
    print(f"[init] Copied {len(fm_indices)} head rows from pretrained 150-d head.")


def macro_auroc_numpy(y_true: np.ndarray, y_score: np.ndarray) -> tuple[float, int]:
    from sklearn.metrics import roc_auc_score
    K = y_true.shape[1]
    aucs = []
    for k in range(K):
        yt = y_true[:, k]
        ys = y_score[:, k]
        if len(np.unique(yt)) < 2:
            continue
        aucs.append(roc_auc_score(yt, ys))
    if len(aucs) == 0:
        return 0.0, 0
    return float(np.mean(aucs)), len(aucs)


@torch.no_grad()
def infer_collect(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    all_y, all_s = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True).float()
        logits = model(x)
        scores = torch.sigmoid(logits).detach().cpu().numpy().astype(np.float32)
        all_y.append(y.cpu().numpy().astype(np.float32))
        all_s.append(scores)
    return np.concatenate(all_y, axis=0), np.concatenate(all_s, axis=0)


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float):
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best = None
        self.bad_epochs = 0

    def __call__(self, metric: float) -> bool:
        if self.best is None:
            self.best = float(metric)
            return False
        if float(metric) > self.best + self.min_delta:
            self.best = float(metric)
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


def parse_args():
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

    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-5)

    ap.add_argument("--early_stop_lr", type=float, default=1e-5)
    ap.add_argument("--early_stop_patience", type=int, default=10)
    ap.add_argument("--early_stop_min_delta", type=float, default=1e-4)

    ap.add_argument("--scheduler_patience", type=int, default=3)
    ap.add_argument("--scheduler_factor", type=float, default=0.1)

    ap.add_argument("--seed", type=int, default=2025)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--freeze_backbone", action="store_true")

    return ap.parse_args()


def main():
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed)

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"[env] device={device}")

    tmpdir = os.environ.get("TMPDIR", "/tmp")
    print(f"[env] TMPDIR={tmpdir}")

    t_extract0 = time.time()
    train_root = extract_tar(args.train_tar, tmpdir, "train")
    val_root = extract_tar(args.val_tar, tmpdir, "val")
    print(f"[extract] time={(time.time()-t_extract0)/60:.2f} min")
    print(f"[paths] train_root={train_root}")
    print(f"[paths] val_root  ={val_root}")

    train_df = read_manifest(args.train_csv)
    val_df = read_manifest(args.val_csv)

    train_ds = ManifestDataset(train_df, segments_root=str(train_root), fm_indices=FM_INDICES_IN_150, file_col=args.file_col)
    val_ds = ManifestDataset(val_df, segments_root=str(val_root), fm_indices=FM_INDICES_IN_150, file_col=args.file_col)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=True, drop_last=False
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True, drop_last=False
    )

    model = Net1D(
        in_channels=1,
        base_filters=64,
        ratio=1,
        filter_list=[64, 160, 160, 400, 400, 1024, 1024],
        m_blocks_list=[2, 2, 2, 3, 3, 4, 4],
        kernel_size=16,
        stride=2,
        groups_width=16,
        n_classes=len(FM_INDICES_IN_150),
        use_bn=False,
        use_do=False,
        return_features=False,
        verbose=False,
    ).to(device)

    pretrained_sd = load_pretrained_backbone(model, args.ckpt)
    init_shared_head_from_pretrained(model, pretrained_sd, FM_INDICES_IN_150)

    if args.freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False
        for p in model.dense.parameters():
            p.requires_grad = True
        print("[freeze] backbone frozen; training head only")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = optim.Adam(
        filter(lambda p: p.requires_grad, model.parameters()),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=args.scheduler_patience, factor=args.scheduler_factor, mode="max"
    )
    early_stopping = EarlyStopping(args.early_stop_patience, args.early_stop_min_delta)

    # ---- NEW: generic best checkpoint path + best epoch tracking ----
    best_ckpt_path = out_dir / "best.pth"
    best_meta_path = out_dir / "best_meta.json"
    best_val_auroc = -1.0
    best_epoch = -1

    global_t0 = time.time()
    epoch_times = []

    for epoch in range(args.epochs):
        ep_t0 = time.time()
        print(f"\nEpoch {epoch+1}/{args.epochs}")

        # ---- train ----
        model.train()
        tr_loss = 0.0
        for x, y in train_loader:
            x = x.to(device, non_blocking=True).float()
            y = y.to(device, non_blocking=True).float()

            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            tr_loss += loss.item()

        tr_loss /= max(1, len(train_loader))
        print(f"Train Loss: {tr_loss:.4f}")

        # ---- val ----
        val_gt, val_pred = infer_collect(model, val_loader, device)
        val_macro_auroc, valid_cnt = macro_auroc_numpy(val_gt, val_pred)
        print(f"Val Macro AUROC: {val_macro_auroc:.4f} | Valid labels: {valid_cnt}/{len(FM_INDICES_IN_150)}")

        # scheduler step
        cur_lr = optimizer.param_groups[0]["lr"]
        scheduler.step(val_macro_auroc)
        new_lr = optimizer.param_groups[0]["lr"]
        if new_lr != cur_lr:
            print(f"LR reduced: {cur_lr:.6f} -> {new_lr:.6f}")

        # ---- NEW: save best to generic name and log epoch ----
        if val_macro_auroc > best_val_auroc:
            best_val_auroc = float(val_macro_auroc)
            best_epoch = int(epoch + 1)

            torch.save(
                {
                    "epoch": best_epoch,
                    "state_dict": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "val_auroc": best_val_auroc,
                    "config": vars(args),
                    "fm_indices": FM_INDICES_IN_150,
                },
                best_ckpt_path,
            )

            with open(best_meta_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "best_epoch": best_epoch,
                        "best_val_macro_auroc": best_val_auroc,
                        "best_checkpoint": str(best_ckpt_path),
                    },
                    f,
                    indent=2,
                )

            print(f"[SAVED] best.pth updated | best_epoch={best_epoch} | best_val_macro_auroc={best_val_auroc:.4f}")

        # epoch timing
        ep_dt = time.time() - ep_t0
        epoch_times.append(ep_dt)
        avg_ep = float(np.mean(epoch_times))
        remaining = (args.epochs - (epoch + 1)) * avg_ep
        elapsed = time.time() - global_t0
        print(
            f"Epoch {epoch+1} duration: {ep_dt:.1f}s | avg: {avg_ep:.1f}s | "
            f"elapsed: {elapsed/60:.1f} min | ETA: {remaining/60:.1f} min"
        )

        # stopping conditions
        if optimizer.param_groups[0]["lr"] < args.early_stop_lr:
            print(f"LR floor reached (< {args.early_stop_lr:.2e}) — stopping.")
            break
        if early_stopping(val_macro_auroc):
            print("Early stopping triggered.")
            break

    print(f"Training complete | Best Val Macro AUROC: {best_val_auroc:.4f} @ epoch {best_epoch}")
    print(f"Best checkpoint: {best_ckpt_path}")


if __name__ == "__main__":
    main()