"""
CinC 2021 adult 12-lead experiments (Chapman, CPSC, G12EC, PTB): fine-tuned
ECGFounder, two models trained from scratch, and direct evaluation of
ECGFounder without local training. All 17 labels are known to ECGFounder.

    python cinc/run.py --dataset CPSC --model direct
    python cinc/run.py --dataset CPSC --model ft --budgets 100 500 1000 full

Split: only 500 Hz recordings; shuffled with seed 42; the first
min(2000, 20%) recordings form the test set and the rest the training pool.

Models
  ft      ECGFounder backbone; the 17-row head starts from the matching rows of
          the pretrained head. 10 epochs, lr 1e-4.
  net1d   Same Net1D architecture, random init, 30 epochs, lr 1e-3.
  resnet  SE-ResNet1D, random init, 30 epochs, lr 1e-3.
  direct  Pretrained ECGFounder as is; the 17 labels are read from their rows
          of the 150-label head.

Training: random 10 s clips, BCE loss, Adam (no weight decay), batch 256, fixed
number of epochs (no validation set). Evaluation: patch-averaged predictions.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.io import loadmat
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.ecg import (ClipDataset, PatchDataset, load_backbone,  # noqa: E402
                        per_label_auroc, predict_patches, set_seeds)
from common.net1d import ecgfounder_net1d  # noqa: E402
from common.resnet import SEResNet1D  # noqa: E402

SEED, TEST_SIZE, BATCH_SIZE, FS = 42, 2000, 256, 500
TRAIN = {"ft": dict(epochs=10, lr=1e-4),
         "net1d": dict(epochs=30, lr=1e-3),
         "resnet": dict(epochs=30, lr=1e-3)}

# SNOMED code -> (label, row in ECGFounder's 150-label head)
LABELS = {
    "270492004": ("1st degree av block", 79),
    "164889003": ("atrial fibrillation", 5),
    "164890007": ("atrial flutter", 32),
    "713426002": ("incomplete right bundle branch block", 18),
    "445118002": ("left anterior fascicular block", 36),
    "39732003":  ("left axis deviation", 8),
    "164909002": ("left bundle branch block", 20),
    "251146004": ("low qrs voltages", 15),
    "284470004": ("premature atrial contraction", 16),
    "47665007":  ("right axis deviation", 37),
    "59118001":  ("right bundle branch block", 11),
    "427393009": ("sinus arrhythmia", 34),
    "426177001": ("sinus bradycardia", 4),
    "427084000": ("sinus tachycardia", 6),
    "164934002": ("t wave abnormal", 14),
    "59931005":  ("t wave inversion", 23),
    "426783006": ("sinus rhythm", 3),
}
CODES = list(LABELS)
NAMES = [LABELS[c][0] for c in CODES]
TASK_INDEX = [LABELS[c][1] for c in CODES]


def load_mat(path):
    sig = np.asarray(loadmat(path)["val"], dtype=np.float64)
    if sig.shape[0] != 12 and sig.shape[1] == 12:
        sig = sig.T
    return sig


def split(df):
    df = df[df["fs"] == FS]
    n_test = min(TEST_SIZE, int(0.2 * len(df)))
    df = df.sample(frac=1, random_state=SEED).reset_index(drop=True)
    return df.iloc[:n_test].reset_index(drop=True), df.iloc[n_test:].reset_index(drop=True)


def build_model(kind, pretrained):
    if kind == "resnet":
        return SEResNet1D(in_channels=12, n_classes=len(CODES))
    if kind == "net1d":
        return ecgfounder_net1d(in_channels=12, n_classes=len(CODES))
    model = copy.deepcopy(pretrained)          # ft: pretrained backbone, new 17-row head
    model.dense = nn.Linear(model.dense.in_features, len(CODES))
    with torch.no_grad():                      # every row starts from its pretrained row
        model.dense.weight.copy_(pretrained.dense.weight[TASK_INDEX])
        model.dense.bias.copy_(pretrained.dense.bias[TASK_INDEX])
    return model


def train(model, kind, train_df, device):
    cfg = TRAIN[kind]
    labels = train_df[CODES].to_numpy(dtype=np.float32)
    loader = DataLoader(ClipDataset(train_df["path"], labels, load_mat, seed=SEED),
                        batch_size=BATCH_SIZE, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.BCEWithLogitsLoss()
    model.train()
    for epoch in range(1, cfg["epochs"] + 1):
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item()
        print(f"  epoch {epoch:2d}  loss {total / len(loader):.4f}")
    return model


def report(gt, pred, out_csv):
    table = per_label_auroc(gt, pred, NAMES)
    table.to_csv(out_csv, index=False)
    print(f"  test macro-AUROC {table.auroc.mean():.3f}  -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="CinC 2021 experiments")
    ap.add_argument("--dataset", required=True, choices=["Chapman", "CPSC", "G12EC", "PTB"])
    ap.add_argument("--model", required=True, choices=["ft", "net1d", "resnet", "direct"])
    ap.add_argument("--budgets", nargs="+",
                    default=["100", "500", "1000", "3000", "6000", "8000", "10000", "full"],
                    help="training-set sizes; sizes >= the pool are skipped; 'full' = whole pool")
    ap.add_argument("--data-dir", type=Path, default=Path("data/cinc"),
                    help="folder with the CSVs written by prepare_data.py")
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/12_lead_ECGFounder.pth"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/cinc"))
    args = ap.parse_args()

    set_seeds(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    test_df, pool = split(pd.read_csv(args.data_dir / f"{args.dataset}.csv"))
    print(f"{args.dataset}: test {len(test_df)}  training pool {len(pool)} recordings")
    test_set = PatchDataset(test_df["path"], test_df[CODES].to_numpy(dtype=np.float32), load_mat)

    pretrained = ecgfounder_net1d(in_channels=12, n_classes=150)
    load_backbone(pretrained, args.checkpoint)
    pretrained = pretrained.to(device)

    if args.model == "direct":
        gt, pred150 = predict_patches(pretrained, test_set, device, "test")
        report(gt, pred150[:, TASK_INDEX], out_dir / "direct.csv")
        return

    sizes = [len(pool) if b == "full" else int(b) for b in args.budgets]
    sizes = [n for n in sizes if n < len(pool)] + ([len(pool)] if "full" in args.budgets else [])
    for n in sizes:
        name = "full" if n == len(pool) else str(n)
        print(f"\n[{args.model} | budget {name}] {n} training recordings")
        sub = pool.sample(n=n, random_state=SEED).reset_index(drop=True)
        model = build_model(args.model, pretrained).to(device)
        for p in model.parameters():
            p.requires_grad = True
        model = train(model, args.model, sub, device)
        gt, pred = predict_patches(model, test_set, device, "test")
        report(gt, pred, out_dir / f"{args.model}_{name}.csv")


if __name__ == "__main__":
    main()
