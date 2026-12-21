"""
Icentia11k ambulatory rhythm experiments (single lead): fine-tuned ECGFounder
(1-lead), two models trained from scratch, and ECGFounder without local
training. Three labels, all known to ECGFounder: NSR, AFIB, AFL.

    python icentia/run.py --model ft --budgets 100 500 1000 3000 20000 40000 200000
    python icentia/run.py --model direct

Models
  ft      1-lead ECGFounder backbone; the 3 output rows start from the matching
          pretrained rows. lr 1e-4, up to 20 epochs.
  net1d   Same Net1D architecture, random init. lr 1e-3, up to 50 epochs.
  resnet  SE-ResNet1D, random init. lr 1e-3, up to 50 epochs.
  direct  Pretrained ECGFounder as is, read from the matching outputs.

Input: 10 s at 250 Hz, filtered, resampled to 500 Hz, z-scored. Training: BCE
loss, Adam (wd 1e-5), batch 64, ReduceLROnPlateau(3, 0.1) on validation
macro-AUROC, stop at lr < 1e-5 or after 10 epochs without improvement, best
validation epoch restored. Sensitivity and specificity use the threshold with
the highest Youden's J on the validation windows.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import resample_poly
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.ecg import (filter_ecg, load_backbone, macro_auroc, per_label_auroc,  # noqa: E402
                        set_seeds, z_score)
from common.net1d import ecgfounder_net1d  # noqa: E402
from common.resnet import SEResNet1D  # noqa: E402
from common.results import add_thresholds, save_run  # noqa: E402

# label -> row of ECGFounder's 150-label head
TASK_INDEX = {"NSR": 1, "AFIB": 5, "AFL": 32}
LABELS = list(TASK_INDEX)
FS_IN, NOTCH_HZ = 250, 60
N_VAL, SUBSET_SEED = 50000, 42
BATCH_SIZE, WEIGHT_DECAY = 64, 1e-5
PATIENCE, MIN_DELTA, PLATEAU_PATIENCE, PLATEAU_FACTOR, MIN_LR = 10, 1e-4, 3, 0.1, 1e-5
TRAIN = {
    "ft":     dict(lr=1e-4, epochs=20),
    "net1d":  dict(lr=1e-3, epochs=50),
    "resnet": dict(lr=1e-3, epochs=50),
}


class WindowDataset(Dataset):
    def __init__(self, df, root: Path):
        self.files = [root / "windows" / f"{p}.npy" for p in df["patient"]]
        self.rows = df["row"].to_numpy()
        self.y = df[LABELS].to_numpy(dtype=np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        sig = np.load(self.files[i], mmap_mode="r")[self.rows[i]]
        sig = np.nan_to_num(sig)[None].astype(np.float64)            # (1, 2500)
        sig = resample_poly(filter_ecg(sig, FS_IN, NOTCH_HZ), up=2, down=1, axis=1)
        return torch.from_numpy(z_score(sig).astype(np.float32)), torch.from_numpy(self.y[i])


def round_robin(df, n, seed):
    """Pick n rows, one random window per patient at a time, to cover many patients."""
    rng = np.random.default_rng(seed)
    queues = {}
    for pid, g in df.groupby("patient", sort=False):
        idx = g.index.to_numpy().copy()
        rng.shuffle(idx)
        queues[pid] = idx.tolist()
    patients = list(queues)
    rng.shuffle(patients)
    chosen = []
    while patients and len(chosen) < n:
        chosen += [queues[p].pop() for p in patients[:n - len(chosen)]]
        patients = [p for p in patients if queues[p]]
    return chosen


def subsample(df, n, seed=SUBSET_SEED):
    """n windows, shared between the labels in proportion to their positives."""
    if n >= len(df):
        return df
    pos = df[LABELS].sum()
    share = pos / pos.sum() * n
    target = np.floor(share).astype(int)
    for label in (share - target).sort_values(ascending=False, kind="stable").index[:n - target.sum()]:
        target[label] += 1
    chosen = []
    for j, label in enumerate(LABELS):
        pool = df[(df[label] == 1) & ~df.index.isin(chosen)]
        chosen += round_robin(pool, target[label], seed + j)
    if len(chosen) < n:          # a label ran out of windows: top up from the rest
        chosen += round_robin(df[~df.index.isin(chosen)], n - len(chosen), seed + len(LABELS))
    return df.loc[chosen]


def make_loader(df, root, shuffle=False, workers=4):
    return DataLoader(WindowDataset(df, root), batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=workers, pin_memory=True, persistent_workers=workers > 0)


def build_model(kind, ckpt):
    if kind == "resnet":
        return SEResNet1D(in_channels=1, n_classes=len(LABELS), kaiming_init=False)
    model = ecgfounder_net1d(in_channels=1, n_classes=len(LABELS))
    if kind == "ft":
        state = load_backbone(model, ckpt)
        rows = list(TASK_INDEX.values())
        with torch.no_grad():
            model.dense.weight.copy_(state["dense.weight"][rows])
            model.dense.bias.copy_(state["dense.bias"][rows])
    return model


@torch.no_grad()
def predict(model, dl, device):
    model.eval()
    gt, pred = [], []
    for x, y in dl:
        pred.append(torch.sigmoid(model(x.to(device))).cpu().numpy())
        gt.append(y.numpy())
    return np.concatenate(gt), np.concatenate(pred)


def train(model, cfg, train_dl, val_dl, device):
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", patience=PLATEAU_PATIENCE, factor=PLATEAU_FACTOR)
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state = -1.0, None
    stop_best, stop_count = None, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for x, y in train_dl:
            loss = loss_fn(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        val_auc = macro_auroc(*predict(model, val_dl, device))
        print(f"  epoch {epoch:2d}  loss {total / len(train_dl):.4f}  val macro-AUROC {val_auc:.4f}")

        sched.step(val_auc)
        if val_auc > best_auc:
            best_auc, best_state = val_auc, copy.deepcopy(model.state_dict())
        if opt.param_groups[0]["lr"] < MIN_LR:
            break
        # early stopping: an improvement must reach MIN_DELTA to reset the counter
        if stop_best is None or val_auc - stop_best >= MIN_DELTA:
            stop_best, stop_count = val_auc, 0
        else:
            stop_count += 1
            if stop_count >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def report(val, test, out_csv, model=None):
    """val, test: (windows, labels, scores)."""
    val, test = ((df["record"] + "_" + df["start"].astype(str), y, p) for df, y, p in (val, test))
    table = add_thresholds(per_label_auroc(*test[1:], LABELS, ["KNOWN"] * len(LABELS)),
                           *val[1:], *test[1:])
    save_run(out_csv, table, LABELS, val, test, model)
    print(f"  test macro-AUROC {table.auroc.mean():.3f}  -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="Icentia11k experiments")
    ap.add_argument("--model", required=True, choices=["ft", "net1d", "resnet", "direct"])
    ap.add_argument("--budgets", nargs="+", type=int,
                    default=[100, 500, 1000, 3000, 20000, 40000, 200000],
                    help="numbers of training windows")
    ap.add_argument("--data-dir", type=Path, default=Path("data/icentia"),
                    help="folder with windows_p*.csv and windows/")
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/1_lead_ECGFounder.pth"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/icentia"))
    ap.add_argument("--save-weights", action="store_true",
                    help="also save the trained weights (<out-dir>/<model>_<budget>.pth)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2025, help="initialisation and shuffling")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(args.data_dir.glob("windows_p*.csv"))
    if not files:
        ap.error(f"no windows_p*.csv in {args.data_dir}; run icentia/build_windows.py first")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    train_df, val_df, test_df = (df[df["split"] == s] for s in ("train", "val", "test"))
    val_df = subsample(val_df, N_VAL)
    print(f"train {len(train_df)}  val {len(val_df)}  test {len(test_df)} windows")
    val_dl = make_loader(val_df, args.data_dir, workers=args.workers)
    test_dl = make_loader(test_df, args.data_dir, workers=args.workers)

    if args.model == "direct":
        model = ecgfounder_net1d(in_channels=1, n_classes=150)
        load_backbone(model, args.checkpoint)
        model.to(device)
        val, test = ((df, gt, pred150[:, list(TASK_INDEX.values())]) for df, (gt, pred150) in
                     ((df, predict(model, dl, device)) for df, dl in
                      ((val_df, val_dl), (test_df, test_dl))))
        report(val, test, args.out_dir / "direct.csv")
        return

    for n in args.budgets:
        sub = subsample(train_df, n)
        print(f"\n[{args.model} | budget {n}] {len(sub)} training windows")
        set_seeds(args.seed)
        train_dl = make_loader(sub, args.data_dir, shuffle=True, workers=args.workers)
        model = build_model(args.model, args.checkpoint).to(device)
        model = train(model, TRAIN[args.model], train_dl, val_dl, device)
        report((val_df, *predict(model, val_dl, device)), (test_df, *predict(model, test_dl, device)),
               args.out_dir / f"{args.model}_{n}.csv", model if args.save_weights else None)


if __name__ == "__main__":
    main()
