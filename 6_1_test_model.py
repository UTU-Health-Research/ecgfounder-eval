import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import sys, argparse, tarfile, logging
from pathlib import Path
from math import gcd

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
from scipy.signal import resample_poly, medfilt, iirnotch, filtfilt, butter
from sklearn.metrics import roc_auc_score, average_precision_score, roc_curve

from net1d import Net1D


# -----------------------
# Task (3-head)
# -----------------------
KEEP_LABEL_IDS = [1, 5, 32]
IDX_TO_NAME = {1: "NSR", 5: "AFIB", 32: "AFL"}
LABELS = [IDX_TO_NAME[i] for i in KEEP_LABEL_IDS]
LABEL_PREFIX = "label_"

FS_IN = 250
FS_OUT = 500
SECONDS = 10
T_OUT = FS_OUT * SECONDS


def setup_logger(log_path: str):
    logger = logging.getLogger("eval3")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s - %(message)s")

    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler(sys.stdout)
    ch.setFormatter(fmt)
    logger.addHandler(ch)
    return logger


# -----------------------
# Safe tar extraction
# -----------------------
def safe_extractall(tf: tarfile.TarFile, path: Path):
    try:
        tf.extractall(path=path, filter="data")
    except TypeError:
        tf.extractall(path=path)

def extract_tar_to_tmp(tar_path: str, tag: str) -> Path:
    tmpdir = Path(os.environ.get("TMPDIR", "/tmp"))
    out = tmpdir / "eval_extract" / tag
    out.mkdir(parents=True, exist_ok=True)

    with tarfile.open(tar_path, "r:*") as tf:
        safe_extractall(tf, out)

    # If tar contains train/val/test folder, return that if it has npy
    for split in ["test", "val", "train"]:
        d = out / split
        if d.is_dir() and any(d.glob("*.npy")):
            return d

    # If exactly one top-level directory with npy, return it
    top_dirs = [p for p in out.iterdir() if p.is_dir()]
    if len(top_dirs) == 1 and any(top_dirs[0].glob("*.npy")):
        return top_dirs[0]

    return out


# -----------------------
# Preprocessing
# -----------------------
def load_npy_as_1lead(path: str) -> np.ndarray:
    x = np.load(path)
    x = np.nan_to_num(x)

    # Accept (T,), (T,1), (1,T)
    if x.ndim == 1:
        x = x[None, :]
    elif x.ndim == 2:
        if x.shape[0] == 1:
            pass
        elif x.shape[1] == 1:
            x = x.T
        else:
            # Fallback: take first channel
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


# -----------------------
# Manifest
# -----------------------
def resolve_file(value: str, root: Path) -> Path | None:
    p = str(value).strip()
    if not p:
        return None

    if os.path.isabs(p) and Path(p).is_file():
        return Path(p).resolve()

    cand1 = root / p
    if cand1.is_file():
        return cand1.resolve()

    cand2 = root / Path(p).name
    if cand2.is_file():
        return cand2.resolve()

    return None


def read_manifest(manifest_csv: str, segments_root: Path, file_col: str, logger) -> pd.DataFrame:
    df = pd.read_csv(manifest_csv)
    need = [file_col] + [f"{LABEL_PREFIX}{i}" for i in KEEP_LABEL_IDS]
    miss = [c for c in need if c not in df.columns]
    if miss:
        raise ValueError(f"{manifest_csv} missing columns: {miss}")

    df = df.copy()
    df[file_col] = df[file_col].astype(str)

    abs_paths, ok = [], []
    for v in df[file_col].tolist():
        rp = resolve_file(v, segments_root)
        abs_paths.append(str(rp) if rp else "")
        ok.append(rp is not None)

    missing = int((~np.array(ok)).sum())
    if missing:
        logger.warning(f"{missing} rows missing .npy under segments_root; dropping")
    df = df.loc[ok].copy().reset_index(drop=True)
    df["abs_path"] = [p for p, keep in zip(abs_paths, ok) if keep]

    for i in KEEP_LABEL_IDS:
        c = f"{LABEL_PREFIX}{i}"
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int).clip(0, 1)

    logger.info(f"Rows for eval: {len(df)}")
    return df


# -----------------------
# Models
# -----------------------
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

class ResBasicBlock(nn.Module):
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

        self.layer1 = self._make_layer(ResBasicBlock, ch[0], blocks=2)
        self.layer2 = self._make_layer(ResBasicBlock, ch[1], blocks=2, stride=2)
        self.layer3 = self._make_layer(ResBasicBlock, ch[2], blocks=2, stride=2)
        self.layer4 = self._make_layer(ResBasicBlock, ch[3], blocks=2, stride=2)

        self.avgpool = nn.AdaptiveAvgPool1d(1)
        self.fc      = nn.Linear(ch[3] * ResBasicBlock.expansion, n_classes)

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


def build_model(arch: str):
    if arch == "net1d":
        return Net1D(
            in_channels=1,
            base_filters=64,
            ratio=1,
            filter_list=[64,160,160,400,400,1024,1024],
            m_blocks_list=[2,2,2,3,3,4,4],
            kernel_size=16,
            stride=2,
            groups_width=16,
            use_bn=False,
            use_do=False,
            return_features=False,
            verbose=False,
            n_classes=3,
        )
    elif arch == "resnet1d":
        return ResNet1D(in_channel=1, n_classes=3)
    else:
        raise ValueError("--arch must be net1d or resnet1d")


def load_checkpoint(model: nn.Module, ckpt_path: str, device, logger):
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    sd = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt
    if isinstance(sd, dict):
        sd = {k.replace("module.", "").replace("model.", ""): v for k, v in sd.items()}
    model.load_state_dict(sd, strict=True)
    logger.info(f"Loaded ckpt: {ckpt_path}")


# -----------------------
# Eval
# -----------------------
@torch.no_grad()
def infer(model, df: pd.DataFrame, batch_size: int, device):
    gt_cols = [f"{LABEL_PREFIX}{i}" for i in KEEP_LABEL_IDS]

    all_gt, all_pred, files = [], [], []
    bx, by, bf = [], [], []

    def flush():
        x = torch.from_numpy(np.stack(bx, axis=0)).float().to(device)
        logits = model(x)  # (B,3)
        probs = torch.sigmoid(logits).cpu().numpy()
        all_pred.append(probs)
        all_gt.append(np.stack(by, axis=0))
        files.extend(bf)

    for _, r in df.iterrows():
        x = preprocess(r["abs_path"])
        y = r[gt_cols].to_numpy(dtype=np.float32)  # (3,)
        bx.append(x); by.append(y); bf.append(Path(r["abs_path"]).name)
        if len(bx) == batch_size:
            flush(); bx, by, bf = [], [], []
    if bx:
        flush()

    return np.vstack(all_gt), np.vstack(all_pred), files


def compute_macro_auc(per_class_aucs):
    vals = [a for a in per_class_aucs if not np.isnan(a)]
    return float(np.mean(vals)) if vals else np.nan


def plot_roc(all_gt, all_pred, out_png, title_prefix=""):
    cmap = plt.get_cmap("tab10")
    per_class_aucs = []

    fig, ax = plt.subplots(figsize=(8,7))
    plotted = 0
    for i, lab in enumerate(LABELS):
        y = all_gt[:, i]
        p = all_pred[:, i]
        if len(np.unique(y)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, p)
        auc_i = roc_auc_score(y, p)
        per_class_aucs.append(auc_i)
        ax.plot(fpr, tpr, color=cmap(i), lw=2, label=f"{lab} (AUC={auc_i:.3f})")
        plotted += 1

    macro_auc = compute_macro_auc(per_class_aucs)
    ax.plot([0,1],[0,1], ":", color="gray", label="Chance (AUC=0.5)")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    title = f"{title_prefix} ROC ({plotted}/3)"
    if not np.isnan(macro_auc):
        title += f" | Macro-AUC={macro_auc:.3f}"
    ax.set_title(title)
    ax.legend(loc="lower right")

    fig.savefig(out_png, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return macro_auc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=["net1d", "resnet1d"])
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest_csv", required=True)

    # NEW: provide either windows_tar OR segments_root
    ap.add_argument("--windows_tar", default=None, help="Tar(.gz) containing .npy windows. Optional if --segments_root is set.")
    ap.add_argument("--segments_root", default=None, help="Path to already-extracted directory containing .npy windows.")

    ap.add_argument("--file_col", default="file")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--gpu_id", type=int, default=0)
    ap.add_argument("--out_dir", default="./eval3_out")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(str(out_dir / "eval.log"))

    device = torch.device(f"cuda:{args.gpu_id}" if torch.cuda.is_available() else "cpu")
    logger.info(f"device={device} arch={args.arch}")

    # Decide segments_root
    if args.segments_root is not None:
        segments_root = Path(args.segments_root)
        if not segments_root.exists():
            raise FileNotFoundError(f"--segments_root does not exist: {segments_root}")
        logger.info(f"Using pre-extracted segments_root={segments_root}")
    else:
        if args.windows_tar is None:
            raise ValueError("You must provide --windows_tar or --segments_root")
        segments_root = extract_tar_to_tmp(args.windows_tar, tag=Path(args.windows_tar).stem)
        logger.info(f"Extracted segments_root={segments_root}")

    df = read_manifest(args.manifest_csv, segments_root=segments_root, file_col=args.file_col, logger=logger)
    if len(df) == 0:
        logger.warning("No rows to evaluate.")
        return

    model = build_model(args.arch).to(device)
    load_checkpoint(model, args.ckpt, device=device, logger=logger)
    model.eval()

    all_gt, all_pred, files = infer(model, df, batch_size=args.batch_size, device=device)

    raw = pd.DataFrame(all_gt, columns=[f"gt_label_{i}" for i in KEEP_LABEL_IDS])
    for j, name in enumerate(LABELS):
        raw[f"prob_{name}"] = all_pred[:, j]
    raw.insert(0, "file", files)
    raw_path = out_dir / "raw_predictions.csv"
    raw.to_csv(raw_path, index=False)
    logger.info(f"wrote {raw_path}")

    rows = []
    per_aucs = []
    for j, name in enumerate(LABELS):
        y = all_gt[:, j]
        p = all_pred[:, j]
        auroc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan
        auprc = average_precision_score(y, p) if y.sum() > 0 else np.nan
        per_aucs.append(auroc)
        rows.append({"Label": name, "AUROC": auroc, "AUPRC": auprc, "n": int(len(y)), "n_pos": int(y.sum())})
    macro_auc = compute_macro_auc(per_aucs)
    rows.append({"Label": "MACRO", "AUROC": macro_auc, "AUPRC": np.nan, "n": int(len(all_gt)), "n_pos": ""})

    res = pd.DataFrame(rows)
    res_path = out_dir / "results.csv"
    res.to_csv(res_path, index=False)
    logger.info(f"wrote {res_path}")
    logger.info("\n" + res.to_string(index=False))

    roc_path = out_dir / "roc.png"
    plot_roc(all_gt, all_pred, str(roc_path), title_prefix=Path(args.manifest_csv).stem)
    logger.info(f"wrote {roc_path}")


if __name__ == "__main__":
    main()