"""
VitalDB rhythm classes and the train / validation / test windows.

Nine single-label classes, one per 10 s window. Known classes map to one or
more rows of ECGFounder's 150-label head; novel classes have no match.
"""
import numpy as np
import pandas as pd

SEED = 42
VAL_FRAC = 0.10

# (class, rows in ECGFounder's 150-label head; empty = novel)
CLASS_SPECS = [
    ("N",          (1,)),        # NORMAL SINUS RHYTHM
    ("AFIB/AFL",   (5, 32)),     # ATRIAL FIBRILLATION, ATRIAL FLUTTER
    ("VT",         (98,)),       # VENTRICULAR TACHYCARDIA
    ("SVTA",       (93,)),       # SUPRAVENTRICULAR TACHYCARDIA
    ("MAT",        (149,)),      # MULTIFOCAL ATRIAL TACHYCARDIA
    ("SR-mPVC-BT", ()),          # patterned ventricular ectopy
    ("SR-mPAC-BT", ()),          # patterned atrial ectopy
    ("AVB",        ()),          # AV block, degree not recorded
    ("SND",        ()),          # sinus node dysfunction
]
CLASSES = [c for c, _ in CLASS_SPECS]
N_CLASSES = len(CLASSES)
LABEL2IDX = {c: i for i, c in enumerate(CLASSES)}
KNOWN_ROWS = {i: rows for i, (_, rows) in enumerate(CLASS_SPECS) if rows}
SUBSETS = ["KNOWN" if i in KNOWN_ROWS else "NOVEL" for i in range(N_CLASSES)]
NORMAL_ECG_TASK_INDEX = 2   # novel classes are scored 1 - p(NORMAL ECG) in direct evaluation


def carve_validation(train_df, val_frac=VAL_FRAC, seed=SEED):
    """Take ~10% of the training patients of each class (by each patient's most
    frequent class) as the validation set; at least one patient per class."""
    rng = np.random.RandomState(seed)
    dominant = train_df.groupby("case_id")["label"].agg(lambda s: s.value_counts().idxmax())
    val_cases = set()
    for label in CLASSES:
        cands = [c for c in dominant[dominant == label].index if c not in val_cases]
        if not cands:
            continue
        n_take = max(1, int(round(len(cands) * val_frac)))
        n_take = min(n_take, max(1, len(cands) - 1))
        val_cases.update(rng.choice(cands, size=n_take, replace=False).tolist())
    in_val = train_df["case_id"].isin(val_cases)
    return train_df[~in_val].reset_index(drop=True), train_df[in_val].reset_index(drop=True)


def subsample(fit_df, n, seed=SEED, floor=1):
    """n training windows: `floor` windows of every class first, the rest
    drawn at random from the remaining windows. n=None: all windows."""
    if n is None or n >= len(fit_df):
        return fit_df.reset_index(drop=True)
    rng = np.random.RandomState(seed)
    parts = []
    for c in CLASSES:
        pool = fit_df[fit_df["label"] == c]
        if min(floor, len(pool)):
            parts.append(pool.sample(n=min(floor, len(pool)), random_state=rng))
    forced = pd.concat(parts)
    rest = fit_df.drop(forced.index).sample(n=n - len(forced), random_state=rng)
    return pd.concat([forced, rest]).reset_index(drop=True)


def prepare_splits(windows_csv, budget=None, seed=SEED):
    """windows_split.csv -> (train, val, test) for one training budget."""
    df = pd.read_csv(windows_csv)
    df = df[df["label"].isin(LABEL2IDX)].reset_index(drop=True)
    test = df[df["split"] == "test"].reset_index(drop=True)
    fit, val = carve_validation(df[df["split"] == "train"], seed=seed)
    return subsample(fit, budget, seed=seed), val, test
