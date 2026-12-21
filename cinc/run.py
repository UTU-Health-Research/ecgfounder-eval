"""
CinC 2021 adult 12-lead experiments (Chapman, CPSC, G12EC, PTB): fine-tuned
ECGFounder, two models trained from scratch, and direct evaluation of
ECGFounder without local training. All 17 labels are known to ECGFounder.

    python cinc/run.py --dataset CPSC --model direct
    python cinc/run.py --dataset CPSC --model ft --budgets 100 500 1000 3000 full

Split: the 72/8/20 % train/validation/test split written by split.py (500 Hz
recordings only). A label is evaluated if it has at least 5 positives in the
dataset.

Models
  ft      ECGFounder backbone; the 17-row head starts from the matching rows of
          the pretrained head. lr 1e-4, ReduceLROnPlateau(3, 0.1), stop at lr < 1e-5.
  net1d   Same Net1D architecture, random init.
  resnet  SE-ResNet1D, random init. Both scratch models: lr 1e-3,
          ReduceLROnPlateau(5, 0.5), stop at lr < 1e-6.
  direct  Pretrained ECGFounder as is; the 17 labels are read from their rows
          of the 150-label head.

Training: one random 10 s clip per recording and epoch, z-score per recording,
BCE loss, Adam (wd 1e-5), batch 32, up to 50 epochs, early stopping after 10
epochs without an improvement of 1e-4 in validation macro-AUROC; the best
validation epoch is kept. Validation and test average the predictions over
sliding 10 s windows covering the whole recording. Sensitivity and specificity
use the threshold with the highest Youden's J on the validation recordings.

Test recordings that are copies of another recording are left out; run
find_duplicates.py first to list them.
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
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common.ecg import (OVERLAP, SEG_LEN, extract_patches, load_backbone,  # noqa: E402
                        random_clip, set_seeds, z_score)
from common.net1d import ecgfounder_net1d  # noqa: E402
from common.resnet import SEResNet1D  # noqa: E402
from common.results import add_thresholds, save_run  # noqa: E402

SEED, FS, MIN_POSITIVES, MIN_TEST_POSITIVES = 42, 500, 5, 10
BATCH_SIZE, WEIGHT_DECAY, MAX_EPOCHS, PATIENCE, MIN_DELTA = 32, 1e-5, 50, 10, 1e-4
SCRATCH = dict(lr=1e-3, plateau_patience=5, plateau_factor=0.5, min_lr=1e-6)
TRAIN = {"ft": dict(lr=1e-4, plateau_patience=3, plateau_factor=0.1, min_lr=1e-5),
         "net1d": SCRATCH, "resnet": SCRATCH}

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
TASK_INDEX = [LABELS[c][1] for c in CODES]


def load_signal(path):
    """(12, T) recording, z-scored over all leads."""
    return z_score(np.asarray(loadmat(path)["val"], dtype=np.float64))


class TrainClips(Dataset):
    """A new random clip per recording and epoch, seeded by (seed, epoch, index)."""

    def __init__(self, df, seed):
        self.paths, self.y = df["path"].tolist(), df[CODES].to_numpy(np.float32)
        self.seed, self.epoch = seed, 0

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        rng = np.random.default_rng([self.seed, self.epoch, i])
        clip = random_clip(load_signal(self.paths[i]), SEG_LEN, rng)
        return torch.from_numpy(clip.astype(np.float32)), torch.from_numpy(self.y[i])


class Windows(Dataset):
    def __init__(self, df):
        self.paths = df["path"].tolist()

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        return torch.from_numpy(extract_patches(load_signal(self.paths[i])).astype(np.float32))


def load_windows(df, workers):
    """Sliding windows of all recordings, and the recording index of each window."""
    parts = [w.clone() for w in DataLoader(Windows(df), batch_size=None, num_workers=workers)]
    owner = torch.repeat_interleave(torch.arange(len(parts)), torch.tensor([len(p) for p in parts]))
    return torch.cat(parts), owner


def read_dataset(data_dir, name):
    """Recordings of one dataset in the order of its split file, with a 'split' column."""
    path = data_dir / "splits" / f"{name}.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found; run cinc/split.py first")
    split = pd.read_csv(path)
    df = pd.read_csv(data_dir / f"{name}.csv")
    df["record"] = [Path(p).stem for p in df["path"]]
    df = split.merge(df[df["fs"] == FS], on="record", how="left")
    missing = df["path"].isna()
    if missing.any():
        print(f"[warn] {missing.sum()} recordings of the split are missing from "
              f"{data_dir / (name + '.csv')}; results will not match exactly")
    return df[~missing].reset_index(drop=True)


def drop_duplicates(test, name, data_dir):
    """Leave out the test recordings that are copies of another recording."""
    path = data_dir / "test_exclusions.csv"
    if not path.exists():
        raise SystemExit(f"{path} not found; run cinc/find_duplicates.py first")
    listed = pd.read_csv(path)
    drop = test["record"].isin(listed.loc[listed["dataset"] == name, "record"])
    print(f"{name}: {drop.sum()} of {len(test)} test recordings left out as duplicates")
    return test[~drop].reset_index(drop=True)


def subsample(train, budget, seed):
    if budget == "full":
        return train
    n = int(budget)
    if n >= len(train):
        raise ValueError(f"budget {n} is not smaller than the training set ({len(train)})")
    idx = np.random.default_rng(seed).choice(len(train), size=n, replace=False)
    return train.iloc[np.sort(idx)].reset_index(drop=True)


def build_model(kind, ckpt, seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if kind == "resnet":
        return SEResNet1D(in_channels=12, n_classes=len(CODES))
    model = ecgfounder_net1d(in_channels=12, n_classes=150 if kind == "direct" else len(CODES))
    if kind in ("ft", "direct"):
        state = load_backbone(model, ckpt)
        if kind == "ft":
            with torch.no_grad():
                model.dense.weight.copy_(state["dense.weight"][TASK_INDEX])
                model.dense.bias.copy_(state["dense.bias"][TASK_INDEX])
    return model


@torch.no_grad()
def predict(model, windows, owner, device, batch_size=128):
    """Mean window probability per recording."""
    model.eval()
    probs = torch.cat([torch.sigmoid(model(windows[i:i + batch_size].to(device))).double().cpu()
                       for i in range(0, len(windows), batch_size)])
    total = torch.zeros(int(owner.max()) + 1, probs.shape[1], dtype=torch.float64)
    return (total.index_add_(0, owner, probs) / torch.bincount(owner)[:, None]).numpy()


def aurocs(y, p, evaluated):
    out = np.full(y.shape[1], np.nan)
    for j in np.flatnonzero(evaluated):
        if 0 < y[:, j].sum() < len(y):
            out[j] = roc_auc_score(y[:, j], p[:, j])
    return out


def train(model, cfg, sub, val, y_val, evaluated, device, seed, workers):
    data = TrainClips(sub, seed)
    loader = DataLoader(data, batch_size=BATCH_SIZE, shuffle=True, num_workers=workers,
                        generator=torch.Generator().manual_seed(seed), pin_memory=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", patience=cfg["plateau_patience"], factor=cfg["plateau_factor"])
    loss_fn = nn.BCEWithLogitsLoss()
    best_auc, best_state = -1.0, None
    stop_best, stop_count = None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        data.epoch = epoch                   # the workers are started anew every epoch
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item() * len(x)
        val_auc = float(np.nanmean(aurocs(y_val, predict(model, *val, device), evaluated)))
        print(f"  epoch {epoch:2d}  loss {total / len(data):.4f}  val macro-AUROC {val_auc:.4f}")

        sched.step(val_auc)
        if val_auc > best_auc:
            best_auc, best_state = val_auc, copy.deepcopy(model.state_dict())
        if opt.param_groups[0]["lr"] < cfg["min_lr"]:
            break
        if stop_best is None or val_auc - stop_best >= MIN_DELTA:
            stop_best, stop_count = val_auc, 0
        else:
            stop_count += 1
            if stop_count >= PATIENCE:
                break
    model.load_state_dict(best_state)
    return model


def report(val, test, evaluated, out_csv, model=None):
    """val, test: (recordings, labels, scores)."""
    val, test = ((df["record"], y, p) for df, y, p in (val, test))
    _, y, p = test
    auc = aurocs(y, p, evaluated)
    table = pd.DataFrame({"snomed": CODES, "label": [LABELS[c][0] for c in CODES],
                          "n_pos": y.sum(0).astype(int), "n_neg": (1 - y).sum(0).astype(int),
                          "auroc": auc, "subset": "KNOWN"})
    table = add_thresholds(table, *val[1:], *test[1:])[evaluated]
    save_run(out_csv, table, CODES, val, test, model)
    common = evaluated & (y.sum(0) >= MIN_TEST_POSITIVES)
    print(f"  test macro-AUROC {np.nanmean(auc[evaluated]):.3f} ({evaluated.sum()} labels), "
          f"{np.nanmean(auc[common]):.3f} with >= {MIN_TEST_POSITIVES} test positives "
          f"({common.sum()} labels)  -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="CinC 2021 adult experiments")
    ap.add_argument("--dataset", required=True, choices=["Chapman", "CPSC", "G12EC", "PTB"])
    ap.add_argument("--model", required=True, choices=["ft", "net1d", "resnet", "direct"])
    ap.add_argument("--budgets", nargs="+", default=["100", "500", "1000", "3000", "full"],
                    help="training-set sizes; 'full' = all training recordings")
    ap.add_argument("--data-dir", type=Path, default=Path("data/cinc"),
                    help="folder with the CSVs written by prepare_data.py")
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/12_lead_ECGFounder.pth"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/cinc"))
    ap.add_argument("--save-weights", action="store_true",
                    help="also save the trained weights (<out-dir>/<model>_<budget>.pth)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seeds(args.seed)                     # also makes cuDNN deterministic
    out_dir = args.out_dir / args.dataset
    out_dir.mkdir(parents=True, exist_ok=True)

    df = read_dataset(args.data_dir, args.dataset)
    evaluated = (df[CODES].sum() >= MIN_POSITIVES).to_numpy()
    parts = {s: df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")}
    parts["test"] = drop_duplicates(parts["test"], args.dataset, args.data_dir)
    print(f"{args.dataset}: train {len(parts['train'])}  val {len(parts['val'])}  "
          f"test {len(parts['test'])} recordings, {evaluated.sum()} labels evaluated")
    y_val, y_test = (parts[s][CODES].to_numpy(int) for s in ("val", "test"))
    val, test = (load_windows(parts[s], args.workers) for s in ("val", "test"))

    if args.model == "direct":
        model = build_model("direct", args.checkpoint, args.seed).to(device)
        report((parts["val"], y_val, predict(model, *val, device)[:, TASK_INDEX]),
               (parts["test"], y_test, predict(model, *test, device)[:, TASK_INDEX]),
               evaluated, out_dir / "direct.csv")
        return

    for b in args.budgets:
        sub = subsample(parts["train"], b, args.seed)
        print(f"\n[{args.dataset} | {args.model} | budget {b}] {len(sub)} training recordings")
        model = build_model(args.model, args.checkpoint, args.seed).to(device)
        model = train(model, TRAIN[args.model], sub, val, y_val, evaluated, device,
                      args.seed, args.workers)
        report((parts["val"], y_val, predict(model, *val, device)),
               (parts["test"], y_test, predict(model, *test, device)), evaluated,
               out_dir / f"{args.model}_{b}.csv", model if args.save_weights else None)


if __name__ == "__main__":
    main()
