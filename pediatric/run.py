"""
Pediatric 12-lead experiments: fine-tuned ECGFounder, two models trained from
scratch, and direct evaluation of ECGFounder without local training.

    python pediatric/run.py --model ft --budgets 100 500 1000 3000 full
    python pediatric/run.py --model direct

Models
  ft      ECGFounder backbone + new 35-row head. Known rows copied from the
          pretrained head, novel rows random. lr 1e-4.
  net1d   Same Net1D architecture, random init. lr 1e-3.
  resnet  SE-ResNet1D, random init. lr 1e-3.
  direct  Pretrained ECGFounder as is. Known labels read from their head
          rows; every novel label scored as 1 - p(NORMAL ECG).

Training: random 10 s clips, BCE loss, Adam (wd 1e-5), batch 32, up to 50
epochs, ReduceLROnPlateau on validation macro-AUROC, early stopping
(patience 10), best validation epoch restored. Evaluation: patch-averaged
predictions on the held-out test patients. Sensitivity and specificity use the
threshold with the highest Youden's J on the validation patients.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import wfdb
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.ecg import (ClipDataset, PatchDataset, load_backbone, macro_auroc,  # noqa: E402
                        per_label_auroc, predict_patches, set_seeds)
from common.net1d import ecgfounder_net1d  # noqa: E402
from common.resnet import SEResNet1D  # noqa: E402
from common.results import add_thresholds, save_run  # noqa: E402
import labels as L  # noqa: E402

TRAIN = {  # lr, scheduler patience, scheduler factor, stop when lr falls below
    "ft":     dict(lr=1e-4, plateau_patience=3, plateau_factor=0.1, min_lr=1e-5),
    "net1d":  dict(lr=1e-3, plateau_patience=5, plateau_factor=0.5, min_lr=1e-6),
    "resnet": dict(lr=1e-3, plateau_patience=5, plateau_factor=0.5, min_lr=1e-6),
}
BATCH_SIZE, WEIGHT_DECAY, MAX_EPOCHS = 32, 1e-5, 50
PATIENCE, MIN_DELTA = 10, 1e-4


def build_model(kind, ckpt):
    if kind == "resnet":
        return SEResNet1D(in_channels=12, n_classes=L.N_CLASSES)
    model = ecgfounder_net1d(in_channels=12, n_classes=L.N_CLASSES)
    if kind == "ft":
        state = load_backbone(model, ckpt)
        with torch.no_grad():  # seed known head rows from the pretrained head
            for col, row in enumerate(L.KNOWN_TASK_INDEX):
                model.dense.weight[col] = state["dense.weight"][row]
                model.dense.bias[col] = state["dense.bias"][row]
    return model


def train(model, kind, train_df, val_set, load_fn, device, seed):
    cfg = TRAIN[kind]
    loader = DataLoader(ClipDataset(train_df["Filename"], np.stack(train_df["label"]),
                                    load_fn, seed=seed),
                        batch_size=BATCH_SIZE, shuffle=True)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", patience=cfg["plateau_patience"], factor=cfg["plateau_factor"])
    loss_fn = nn.BCEWithLogitsLoss()

    best_auc, best_state = 0.0, None
    stop_best, stop_count = None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total = 0.0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            opt.zero_grad()
            loss = loss_fn(model(x), y)
            loss.backward()
            opt.step()
            total += loss.item()
        val_auc = macro_auroc(*predict_patches(model, val_set, device, "val"))
        print(f"  epoch {epoch:2d}  loss {total / len(loader):.4f}  val macro-AUROC {val_auc:.4f}")

        sched.step(val_auc)
        if val_auc > best_auc:
            best_auc = val_auc
            best_state = copy.deepcopy(model.state_dict())
        if opt.param_groups[0]["lr"] < cfg["min_lr"]:
            break
        # early stopping: an improvement must exceed MIN_DELTA to reset the counter
        if stop_best is None or val_auc - stop_best >= MIN_DELTA:
            stop_best, stop_count = val_auc, 0
        else:
            stop_count += 1
            if stop_count >= PATIENCE:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def direct_scores(pred150):
    known = pred150[:, L.KNOWN_TASK_INDEX]
    novel = np.repeat(1.0 - pred150[:, [L.NORMAL_ECG_TASK_INDEX]], L.N_NOVEL, axis=1)
    return np.concatenate([known, novel], axis=1)


def report(val, test, out_csv, model=None):
    """val, test: (dataset, labels, scores)."""
    val, test = ((ds.keys, y, p) for ds, y, p in (val, test))
    table = add_thresholds(per_label_auroc(*test[1:], L.LABELS, L.SUBSETS), *val[1:], *test[1:])
    save_run(out_csv, table, L.LABELS, val, test, model)
    k = table.loc[table.subset == "KNOWN", "auroc"].mean()
    n = table.loc[table.subset == "NOVEL", "auroc"].mean()
    print(f"  test macro-AUROC  known {k:.3f}  novel {n:.3f}  all {table.auroc.mean():.3f}"
          f"  -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="Pediatric experiments")
    ap.add_argument("--model", required=True, choices=["ft", "net1d", "resnet", "direct"])
    ap.add_argument("--budgets", nargs="+", default=["100", "500", "1000", "3000", "full"],
                    help="training-set sizes; 'full' = all training recordings")
    ap.add_argument("--data-dir", type=Path, default=Path("data/pediatric"),
                    help="folder with labels.csv and the WFDB records (Child_ecg/)")
    ap.add_argument("--records-dir", type=Path, default=None,
                    help="WFDB record root (default: <data-dir>/Child_ecg)")
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/12_lead_ECGFounder.pth"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/pediatric"))
    ap.add_argument("--save-weights", action="store_true",
                    help="also save the trained weights (<out-dir>/<model>_<budget>.pth)")
    ap.add_argument("--seed", type=int, default=L.SEED)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    records = args.records_dir or args.data_dir / "Child_ecg"
    load_fn = lambda name: wfdb.rdsamp(str(records / name))[0].T  # noqa: E731
    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, test_df = L.prepare_splits(pd.read_csv(args.data_dir / "labels.csv"))
    print(f"split: train {len(train_df)}  val {len(val_df)}  test {len(test_df)} recordings")
    test_set = PatchDataset(test_df["Filename"], np.stack(test_df["label"]), load_fn)
    val_set = PatchDataset(val_df["Filename"], np.stack(val_df["label"]), load_fn)

    if args.model == "direct":
        model = ecgfounder_net1d(in_channels=12, n_classes=150)
        load_backbone(model, args.checkpoint)
        model.to(device)
        val, test = ((ds, gt, direct_scores(pred150)) for ds, (gt, pred150) in
                     ((ds, predict_patches(model, ds, device)) for ds in (val_set, test_set)))
        report(val, test, args.out_dir / "direct.csv")
        return

    for b in args.budgets:
        n = None if b == "full" else int(b)
        sub = L.subsample(train_df, n)
        print(f"\n[{args.model} | budget {b}] {len(sub)} training recordings")
        set_seeds(args.seed)
        model = build_model(args.model, args.checkpoint).to(device)
        model = train(model, args.model, sub, val_set, load_fn, device, args.seed)
        val, test = ((ds, *predict_patches(model, ds, device)) for ds in (val_set, test_set))
        report(val, test, args.out_dir / f"{args.model}_{b}.csv",
               model if args.save_weights else None)


if __name__ == "__main__":
    main()
