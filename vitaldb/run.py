"""
VitalDB intraoperative lead-II rhythm experiments: fine-tuned ECGFounder
(1-lead), two models trained from scratch, and direct evaluation of
ECGFounder without local training.

    python vitaldb/run.py --model direct
    python vitaldb/run.py --model ft --budgets 100 500 1000 3000 full

Models
  ft      1-lead ECGFounder backbone + new 9-row head. Known rows start from
          the mean of their pretrained head rows, novel rows Xavier. lr 1e-4.
  net1d   Same Net1D architecture, random init. lr 1e-3.
  resnet  SE-ResNet1D, random init. lr 1e-3.
  direct  Pretrained ECGFounder as is. Known classes: max over their head
          rows; every novel class scored as 1 - p(NORMAL ECG).

Input: lead II, 0.5-40 Hz band-pass, z-score. Training: cross-entropy, Adam
(wd 1e-5), batch 32, up to 50 epochs, ReduceLROnPlateau(3, 0.1) on validation
macro-AUROC, stop at lr < 1e-5 or after 10 epochs without improvement, best
validation epoch restored. Test labels with fewer than 10 windows are not
scored. Sensitivity and specificity use the threshold with the highest Youden's
J on the validation windows.
"""
import argparse
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.signal import butter, filtfilt
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from common.net1d import ecgfounder_net1d  # noqa: E402
from common.resnet import SEResNet1D  # noqa: E402
from common.results import add_thresholds, save_run  # noqa: E402
import labels as L  # noqa: E402

FS, N_SAMPLES = 500, 5000
BATCH_SIZE, WEIGHT_DECAY, MAX_EPOCHS = 32, 1e-5, 50
PATIENCE, MIN_DELTA, PLATEAU_PATIENCE, PLATEAU_FACTOR, MIN_LR = 10, 1e-4, 3, 0.1, 1e-5
LR = {"ft": 1e-4, "net1d": 1e-3, "resnet": 1e-3}
MIN_TEST_POSITIVES = 10
_B, _A = butter(4, [0.5 / (FS / 2), 40.0 / (FS / 2)], btype="band")


class WindowDataset(Dataset):
    def __init__(self, df, root):
        self.paths = [Path(root) / p for p in df["path"]]
        self.y = [L.LABEL2IDX[c] for c in df["label"]]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        try:
            sig = np.load(self.paths[i])["ecg"][[0], :].astype(np.float32)   # lead II
        except Exception:
            sig = np.zeros((1, N_SAMPLES), dtype=np.float32)
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)[:, :N_SAMPLES]
        sig = np.pad(sig, ((0, 0), (0, N_SAMPLES - sig.shape[1])))
        sig[0] = filtfilt(_B, _A, sig[0])
        sig = (sig - sig.mean()) / (sig.std() + 1e-8)
        return torch.from_numpy(sig.astype(np.float32)), self.y[i]


def loader(df, root, shuffle=False, workers=4):
    return DataLoader(WindowDataset(df, root), batch_size=BATCH_SIZE, shuffle=shuffle,
                      num_workers=workers, pin_memory=True, persistent_workers=workers > 0)


def build_model(kind, ckpt, device):
    if kind == "resnet":
        return SEResNet1D(in_channels=1, n_classes=L.N_CLASSES)
    model = ecgfounder_net1d(in_channels=1, n_classes=L.N_CLASSES)
    if kind == "ft":
        ck = torch.load(ckpt, map_location="cpu", weights_only=False)
        state = ck.get("state_dict", ck)
        model.load_state_dict({k: v for k, v in state.items() if not k.startswith("dense.")},
                              strict=False)
        model.dense = nn.Linear(model.dense.in_features, L.N_CLASSES)
        nn.init.xavier_uniform_(model.dense.weight)
        nn.init.zeros_(model.dense.bias)
        with torch.no_grad():   # known rows: mean of the matching pretrained rows
            for pos, rows in L.KNOWN_ROWS.items():
                model.dense.weight[pos] = state["dense.weight"][list(rows)].mean(dim=0)
                model.dense.bias[pos] = state["dense.bias"][list(rows)].mean()
    return model


@torch.no_grad()
def predict(model, dl, device, softmax=True):
    model.eval()
    probs, ys = [], []
    for x, y in dl:
        out = model(x.to(device))
        probs.append((torch.softmax(out, 1) if softmax else torch.sigmoid(out)).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(probs), np.concatenate(ys)


def macro_auroc(probs, y):
    scores = [roc_auc_score(y == c, probs[:, c]) for c in range(L.N_CLASSES)
              if 0 < (y == c).sum() < len(y)]
    return float(np.mean(scores)) if scores else 0.0


def train(model, train_dl, val_dl, device, lr):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="max", patience=PLATEAU_PATIENCE, factor=PLATEAU_FACTOR)
    loss_fn = nn.CrossEntropyLoss()
    best, best_state, counter = float("-inf"), None, 0
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        total, n = 0.0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += loss.item() * len(y)
            n += len(y)
        score = macro_auroc(*predict(model, val_dl, device))
        print(f"  epoch {epoch:2d}  loss {total / n:.4f}  val macro-AUROC {score:.4f}")
        sched.step(score)
        # keep the best weights on any improvement; only improvements of at
        # least MIN_DELTA reset the patience counter
        if score > best:
            best_state = copy.deepcopy(model.state_dict())
        if score - best >= MIN_DELTA:
            best, counter = score, 0
        else:
            best = max(best, score)
            counter += 1
            if counter >= PATIENCE:
                break
        if opt.param_groups[0]["lr"] < MIN_LR:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model


def direct_scores(p150):
    scores = np.repeat(1.0 - p150[:, [L.NORMAL_ECG_TASK_INDEX]], L.N_CLASSES, axis=1)
    for pos, rows in L.KNOWN_ROWS.items():
        scores[:, pos] = p150[:, list(rows)].max(axis=1)
    return scores


def report(val, test, out_csv, model=None):
    """val, test: (windows, scores, class index of each window)."""
    _, probs, y = test
    rows = []
    for c, name in enumerate(L.CLASSES):
        pos = int((y == c).sum())
        valid = pos >= MIN_TEST_POSITIVES and pos < len(y)
        rows.append({"label": name, "subset": L.SUBSETS[c], "n_pos": pos, "n_neg": len(y) - pos,
                     "auroc": roc_auc_score(y == c, probs[:, c]) if valid else np.nan})
    # one-vs-rest labels, one column per class
    val, test = ((df["window_id"], np.eye(L.N_CLASSES, dtype=int)[y], p) for df, p, y in (val, test))
    t = add_thresholds(pd.DataFrame(rows), *val[1:], *test[1:])
    save_run(out_csv, t, L.CLASSES, val, test, model)
    k = t.loc[t.subset == "KNOWN", "auroc"].mean()
    nv = t.loc[t.subset == "NOVEL", "auroc"].mean()
    print(f"  test macro-AUROC  known {k:.3f}  novel {nv:.3f}  all {t.auroc.mean():.3f}  -> {out_csv}")


def main():
    ap = argparse.ArgumentParser(description="VitalDB experiments")
    ap.add_argument("--model", required=True, choices=["ft", "net1d", "resnet", "direct"])
    ap.add_argument("--budgets", nargs="+", default=["100", "500", "1000", "3000", "full"],
                    help="training-window budgets; 'full' = all training windows")
    ap.add_argument("--data-dir", type=Path, default=Path("data/vitaldb"),
                    help="folder with windows_split.csv and windows/")
    ap.add_argument("--checkpoint", type=Path, default=Path("checkpoints/1_lead_ECGFounder.pth"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/vitaldb"))
    ap.add_argument("--save-weights", action="store_true",
                    help="also save the trained weights (<out-dir>/<model>_<budget>.pth)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=L.SEED)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv = args.data_dir / "windows_split.csv"

    if args.model == "direct":
        _, val, test = L.prepare_splits(csv)
        model = ecgfounder_net1d(in_channels=1, n_classes=150)
        ck = torch.load(args.checkpoint, map_location=device, weights_only=False)
        model.load_state_dict(ck.get("state_dict", ck))
        model.to(device)
        parts = []
        for df in (val, test):
            p150, y = predict(model, loader(df, args.data_dir, workers=args.workers),
                              device, softmax=False)
            parts.append((df, direct_scores(p150), y))
        report(*parts, args.out_dir / "direct.csv")
        return

    for b in args.budgets:
        n = None if b == "full" else int(b)
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        train_df, val_df, test_df = L.prepare_splits(csv, budget=n, seed=args.seed)
        print(f"\n[{args.model} | budget {b}] train {len(train_df)}  val {len(val_df)}  "
              f"test {len(test_df)} windows")
        train_dl = loader(train_df, args.data_dir, shuffle=True, workers=args.workers)
        val_dl = loader(val_df, args.data_dir, workers=args.workers)
        test_dl = loader(test_df, args.data_dir, workers=args.workers)
        model = build_model(args.model, args.checkpoint, device).to(device)
        model = train(model, train_dl, val_dl, device, LR[args.model])
        report((val_df, *predict(model, val_dl, device)), (test_df, *predict(model, test_dl, device)),
               args.out_dir / f"{args.model}_{b}.csv", model if args.save_weights else None)


if __name__ == "__main__":
    main()
