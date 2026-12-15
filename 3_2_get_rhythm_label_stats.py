# 4_get_rhythm_label_stats.py
# Computes:
# 1) label distribution (counts and fractions) per split and overall
# 2) concurrency/co-occurrence matrix between labels (based on y_* == 1 per window)

import pandas as pd
import numpy as np

CSV_PATH = "windows_archived_multi/manifest_all.csv"   # specify collated manifest file
SPLIT_COL = "split"         # column in your CSV

df = pd.read_csv(CSV_PATH)

# --- find label columns ---
label_cols = [c for c in df.columns if c.startswith("y_")]
if not label_cols:
    raise ValueError("No y_* columns found")

# ensure 0/1 ints
Y = df[label_cols].fillna(0).astype(int)

# optional sanity: keep only rows that have at least one label
# df = df[Y.sum(axis=1) > 0].copy()
# Y  = Y.loc[df.index]

# -----------------------------
# 1) LABEL DISTRIBUTION
# -----------------------------
def label_distribution(frame: pd.DataFrame) -> pd.DataFrame:
    Yloc = frame[label_cols].fillna(0).astype(int)
    counts = Yloc.sum(axis=0).rename("count")
    frac = (counts / len(frame)).rename("frac_of_windows")
    return pd.concat([counts, frac], axis=1).sort_values("count", ascending=False)

print("\n=== Overall label distribution ===")
print(label_distribution(df))

if SPLIT_COL in df.columns:
    print("\n=== Label distribution by split ===")
    for split, g in df.groupby(SPLIT_COL):
        print(f"\n--- split={split} (n={len(g)}) ---")
        print(label_distribution(g))

# If you also want distribution by *duration* columns (dur_*)
dur_cols = [c for c in df.columns if c.startswith("dur_")]
if dur_cols:
    print("\n=== Overall duration totals (samples) ===")
    print(df[dur_cols].sum().sort_values(ascending=False))

# -----------------------------
# 2) CONCURRENCY / CO-OCCURRENCE MATRIX
# -----------------------------
# cooc[i,j] = number of windows where both label i and label j are 1
cooc = (Y.T @ Y).astype(int)
cooc.index = label_cols
cooc.columns = label_cols

print("\n=== Co-occurrence matrix (counts of windows with both labels) ===")
print(cooc)

# Also useful: normalized versions
# Jaccard index: |A∩B| / |A∪B|
counts = Y.sum(axis=0).to_numpy()
union = counts[:, None] + counts[None, :] - cooc.to_numpy()
jacc = np.divide(cooc.to_numpy(), union, out=np.zeros_like(cooc, dtype=float), where=union != 0)
jacc = pd.DataFrame(jacc, index=label_cols, columns=label_cols)

print("\n=== Co-occurrence matrix (Jaccard index) ===")
print(jacc)

# Optional: do co-occurrence per split
if SPLIT_COL in df.columns:
    for split, g in df.groupby(SPLIT_COL):
        Yg = g[label_cols].fillna(0).astype(int)
        cooc_g = (Yg.T @ Yg).astype(int)
        cooc_g.index = label_cols
        cooc_g.columns = label_cols
        print(f"\n=== Co-occurrence counts for split={split} ===")
        print(cooc_g)