"""
EchoNext structural heart disease (SHD) detection from 12-lead ECG: fine-tuned
ECGFounder, two models trained from scratch, and ECGFounder without local
training. One binary label, novel to ECGFounder.

    python echonext/run.py --model ft --budgets 100 500 1000 3000 full
    python echonext/run.py --model direct

Models
  ft      ECGFounder backbone + new randomly initialised output. lr 1e-4.
  net1d   Same Net1D architecture, random init. lr 3e-3 (5e-4 for budgets <= 100).
  resnet  SE-ResNet1D, random init. lr 3e-3.
  direct  Pretrained ECGFounder as is; SHD is scored as 1 - p(NORMAL ECG).

Input: 10 s at 250 Hz, filtered, resampled to 500 Hz, z-scored. Training: BCE
loss, Adam (wd 1e-5), batch 256, early stopping on validation AUROC after a
burn-in period, best validation epoch restored. Sensitivity and specificity use
the threshold with the highest Youden's J on the same validation recordings.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.ecg import filter_ecg, load_backbone, per_label_auroc, set_seeds, z_score  # noqa: E402
from common.net1d import ecgfounder_net1d  # noqa: E402
from common.resnet import SEResNet1D  # noqa: E402
from common.results import add_thresholds, save_run  # noqa: E402

LABEL = "shd_moderate_or_greater_flag"
NORMAL_ECG_TASK_INDEX = 2    # row of NORMAL ECG in ECGFounder's 150-label head
FS_IN, N_SAMPLES, NOTCH_HZ = 250, 5000, 50
N_VAL = 1000                 # validation uses the first 1,000 recordings of the val split
BATCH_SIZE, WEIGHT_DECAY, DROPOUT = 256, 1e-5, 0.2
PLATEAU_PATIENCE, PLATEAU_FACTOR, MIN_LR = 10, 0.1, 1e-5

# burn_in: first epochs, which are never selected as the best epoch.
# patience: training stops once the best epoch is more than `patience` epochs old.
TRAIN = {
    "ft":          dict(lr=1e-4, epochs=60, burn_in=1, patience=2),
    "net1d":       dict(lr=3e-3, epochs=100, burn_in=4, patience=2),
    "net1d_small": dict(lr=5e-4, epochs=100, burn_in=4, patience=5),
    "resnet":      dict(lr=3e-3, epochs=100, burn_in=4, patience=2),
}
SMALL_BUDGET = 100           # net1d is unstable at lr 3e-3 with this few recordings


def resample(sig, n_out):
    """Linear interpolation to n_out samples, keeping both end points."""
    x_old = np.linspace(0, 1, sig.shape[1])
    x_new = np.linspace(0, 1, n_out)
    return np.stack([np.interp(x_new, x_old, lead) for lead in sig])


class EchoNextDataset(Dataset):
    """labels: Series whose index is the row of each recording in the waveform file."""

    def __init__(self, waveforms: Path, labels: pd.Series):
        self.path = waveforms
        self.rows = labels.index.to_numpy()
        self.y = labels.to_numpy(dtype=np.float32)
        self.ecg = None      # opened lazily so each worker maps the file itself

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        if self.ecg is None:
            self.ecg = np.load(self.path, mmap_mode="r")
        sig = np.nan_to_num(self.ecg[self.rows[i]], nan=0)[0].T      # (1, 2500, 12) -> (12, 2500)
        sig = z_score(resample(filter_ecg(sig, FS_IN, NOTCH_HZ), N_SAMPLES))
        return torch.from_numpy(sig.astype(np.float32)), torch.tensor([self.y[i]])


def load_labels(data_dir, split) -> pd.Series:
    """Labels of one predefined split, indexed by row in that split's waveform file."""
    meta = pd.read_csv(data_dir / "echonext_metadata_100k.csv", low_memory=False)
    return meta.loc[meta["split"] == split, LABEL].reset_index(drop=True)


def subsample(labels: pd.Series, n, seed) -> pd.Series:
    """About n recordings with the class balance of the full set (n=None: all)."""
    if n is None or n >= len(labels):
        return labels
    return labels.groupby(labels).sample(frac=n / len(labels), random_state=seed)


def make_loader(data_dir, split, labels, shuffle=False, workers=4):
    ds = EchoNextDataset(data_dir / f"EchoNext_{split}_waveforms.npy", labels)
    return DataLoader(ds, batch_size=BATCH_SIZE, shuffle=shuffle, num_workers=workers,
                      pin_memory=True, persistent_workers=workers > 0)


def build_model(kind, ckpt):
    if kind == "resnet":
        return SEResNet1D(in_channels=12, n_classes=1)
    model = ecgfounder_net1d(in_channels=12, n_classes=1, dropout=DROPOUT)
    if kind == "ft":
        load_backbone(model, ckpt)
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
    best_auc, best_epoch, best_state = 0.0, -1, None
    for epoch in range(cfg["epochs"]):
        model.train()
        total = 0.0
        for x, y in train_dl:
            loss = loss_fn(model(x.to(device)), y.to(device))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        val_auc = roc_auc_score(*predict(model, val_dl, device))
        print(f"  epoch {epoch + 1:2d}  loss {total / len(train_dl):.4f}  val AUROC {val_auc:.4f}")

        if epoch < cfg["burn_in"]:
            best_epoch = epoch
        elif val_auc > best_auc:
            best_auc, best_epoch = val_auc, epoch
            best_state = copy.deepcopy(model.state_dict())
        sched.step(val_auc)
        if opt.param_groups[0]["lr"] < MIN_LR or epoch > best_epoch + cfg["patience"]:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def report(val, test, out_csv, model=None):
    """val, test: (labels, scores); the ids are the rows of the waveform files."""
    val, test = ((np.arange(len(y)), y, p) for y, p in (val, test))
    table = add_thresholds(per_label_auroc(*test[1:], [LABEL], ["NOVEL"]), *val[1:], *test[1:])
    save_run(out_csv, table, [LABEL], val, test, model)
    print(f"  test AUROC {table.auroc[0]:.3f}  -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="EchoNext experiments")
    ap.add_argument("--model", required=True, choices=["ft", "net1d", "resnet", "direct"])
    ap.add_argument("--budgets", nargs="+", default=["100", "500", "1000", "3000", "full"],
                    help="training-set sizes; 'full' = all training recordings")
    ap.add_argument("--data-dir", type=Path, default=Path("data/echonext"),
                    help="folder with echonext_metadata_100k.csv and EchoNext_*_waveforms.npy")
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/12_lead_ECGFounder.pth"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/echonext"))
    ap.add_argument("--save-weights", action="store_true",
                    help="also save the trained weights (<out-dir>/<model>_<budget>.pth)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=682518509,
                    help="seed for the training subset, initialisation and shuffling")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    test_dl = make_loader(args.data_dir, "test", load_labels(args.data_dir, "test"),
                          workers=args.workers)
    val_dl = make_loader(args.data_dir, "val", load_labels(args.data_dir, "val")[:N_VAL],
                         workers=args.workers)

    if args.model == "direct":
        model = ecgfounder_net1d(in_channels=12, n_classes=150)
        load_backbone(model, args.checkpoint)
        model.to(device)
        val, test = ((gt, 1.0 - pred150[:, [NORMAL_ECG_TASK_INDEX]]) for gt, pred150 in
                     (predict(model, dl, device) for dl in (val_dl, test_dl)))
        report(val, test, args.out_dir / "direct.csv")
        return

    train_labels = load_labels(args.data_dir, "train")
    for b in args.budgets:
        n = None if b == "full" else int(b)
        sub = subsample(train_labels, n, args.seed)
        print(f"\n[{args.model} | budget {b}] {len(sub)} training recordings")
        small = args.model == "net1d" and len(sub) <= SMALL_BUDGET
        cfg = TRAIN["net1d_small" if small else args.model]
        set_seeds(args.seed)
        train_dl = make_loader(args.data_dir, "train", sub, shuffle=True, workers=args.workers)
        model = build_model(args.model, args.checkpoint).to(device)
        model = train(model, cfg, train_dl, val_dl, device)
        report(predict(model, val_dl, device), predict(model, test_dl, device),
               args.out_dir / f"{args.model}_{b}.csv", model if args.save_weights else None)


if __name__ == "__main__":
    main()
