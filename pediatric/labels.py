"""
Pediatric label space and patient-level split.

Labels are read from the free-text `Disease_desc` field (';'-separated).
35 output columns:

* KNOWN (29): findings that ECGFounder was trained on. Each column is tied to
  one row of ECGFounder's 150-label head (index into tasks.txt); two columns
  are fed by two pediatric terms each (OR-merged).
* NOVEL (6): findings ECGFounder was not trained on.

A column is kept if it has at least 100 positive recordings in the whole
dataset. Ectopy qualifiers (e.g. "Frequent", "Couplets") are not used as labels.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42

# (pediatric term in Disease_desc, ECGFounder label, row in ECGFounder's 150-label head)
KNOWN_SPECS = [
    ("Normal ECG",                           "NORMAL ECG",                                          2),
    ("Sinus bradycardia",                    "SINUS BRADYCARDIA",                                   4),
    ("Sinus tachycardia",                    "SINUS TACHYCARDIA",                                   6),
    ("Otherwise normal ECG",                 "otherwise normal ecg",                                7),
    ("Ventricular premature complex(es)",    "PREMATURE VENTRICULAR COMPLEXES",                     9),
    ("Right bundle-branch block",            "RIGHT BUNDLE BRANCH BLOCK",                          11),
    ("Left atrial enlargement",              "LEFT ATRIAL ENLARGEMENT",                            13),
    ("T-wave abnormality",                   "NONSPECIFIC T WAVE ABNORMALITY",                     14),
    ("Low voltage",                          "LOW VOLTAGE QRS",                                    15),
    ("Atrial premature complex(es)",         "PREMATURE ATRIAL COMPLEXES",                         16),
    ("Incomplete right bundle-branch block", "INCOMPLETE RIGHT BUNDLE BRANCH BLOCK",               18),
    ("Inversion",                            "T WAVE INVERSION NOW EVIDENT IN",                    23),
    ("ST deviation",                         "NONSPECIFIC ST ABNORMALITY",                         25),
    ("Left ventricular hypertrophy",         "LEFT VENTRICULAR HYPERTROPHY",                       26),
    ("Sinus arrhythmia",                     "WITH SINUS ARRHYTHMIA",                              34),
    ("ST deviation with T-wave change",      "NONSPECIFIC ST AND T WAVE ABNORMALITY",              35),
    ("Left anterior fascicular block",       "LEFT ANTERIOR FASCICULAR BLOCK",                     36),
    ("Right-axis deviation",                 "RIGHT AXIS DEVIATION",                               37),
    ("Ectopic atrial tachycardia, unifocal", "ECTOPIC ATRIAL RHYTHM",                              38),
    ("Depression",                           "ST NOW DEPRESSED IN",                                42),
    ("Right atrial enlargement",             "RIGHT ATRIAL ENLARGEMENT",                           60),
    ("Left ventricular high voltage",        "VOLTAGE CRITERIA FOR LEFT VENTRICULAR HYPERTROPHY",  63),
    ("Elevation",                            "ST ELEVATION NOW PRESENT IN",                        68),
    ("First-degree AV block",                "WITH 1ST DEGREE AV BLOCK",                           79),
    ("Prolonged QTc interval",               "PROLONGED QT",                                       80),
    ("Prolonged QT interval",                "PROLONGED QT",                                       80),
    ("Right ventricular hypertrophy",        "RIGHT VENTRICULAR HYPERTROPHY",                      82),
    ("Early repolarization",                 "EARLY REPOLARIZATION",                               99),
    ("Preexcitation syndrome",               "WOLFF-PARKINSON-WHITE",                             107),
    ("Ventricular preexcitation",            "WOLFF-PARKINSON-WHITE",                             107),
    ("Junctional escape complex(es)",        "WITH JUNCTIONAL ESCAPE COMPLEXES",                  129),
]

NOVEL_LABELS = [
    "Abnormal Q wave",
    "Prominent U waves",
    "Hyperkalemia",
    "Sinoatrial node to atrial internal migratory rhythm",
    "Hypocalcemia",
    "Hypokalemia or drug effect",
]

# Output columns: known first (ordered by ECGFounder row), then novel.
KNOWN_TASK_INDEX = sorted({idx for _, _, idx in KNOWN_SPECS})
KNOWN_LABELS = [next(name for _, name, i in KNOWN_SPECS if i == idx) for idx in KNOWN_TASK_INDEX]
N_KNOWN, N_NOVEL = len(KNOWN_LABELS), len(NOVEL_LABELS)
LABELS = KNOWN_LABELS + NOVEL_LABELS
SUBSETS = ["KNOWN"] * N_KNOWN + ["NOVEL"] * N_NOVEL
N_CLASSES = len(LABELS)
assert (N_KNOWN, N_NOVEL) == (29, 6)

_COLUMN_OF_TERM = {term.lower(): KNOWN_TASK_INDEX.index(idx) for term, _, idx in KNOWN_SPECS}
_COLUMN_OF_TERM.update({term.lower(): N_KNOWN + j for j, term in enumerate(NOVEL_LABELS)})

# ECGFounder row "NORMAL ECG": direct evaluation scores every novel label as 1 - p(NORMAL ECG).
NORMAL_ECG_TASK_INDEX = 2


def label_vector(desc) -> np.ndarray:
    vec = np.zeros(N_CLASSES, dtype=np.float32)
    if pd.isna(desc):
        return vec
    for token in str(desc).split(";"):
        col = _COLUMN_OF_TERM.get(token.strip().lower())
        if col is not None:
            vec[col] = 1.0
    return vec


def prepare_splits(df: pd.DataFrame):
    """Patient-level 70/10/20 split (seed 42). Recordings with none of the
    35 labels are dropped after splitting. Returns train, val, test frames
    with a 'label' column holding the 35-dim vectors."""
    df = df.copy()
    df["label"] = df["Disease_desc"].apply(label_vector)

    patients = df["Patient_ID"].unique()
    train_p, test_p = train_test_split(patients, test_size=0.20, random_state=SEED)
    train_p, val_p = train_test_split(train_p, test_size=0.10, random_state=SEED)

    splits = []
    for ids in (train_p, val_p, test_p):
        part = df[df["Patient_ID"].isin(ids)]
        part = part[part["label"].apply(lambda v: v.sum() > 0)]
        splits.append(part.reset_index(drop=True))
    return tuple(splits)


def subsample(train_df: pd.DataFrame, n, seed: int = SEED) -> pd.DataFrame:
    """Random subset of n training recordings (n=None or n >= size: all)."""
    if n is None or n >= len(train_df):
        return train_df
    idx = np.random.default_rng(seed).choice(len(train_df), size=n, replace=False)
    return train_df.iloc[sorted(idx)].reset_index(drop=True)
