"""
Per-label results shared by the experiments: decision thresholds, sensitivity
and specificity, and the files written for each run.

The threshold of a label maximises Youden's J (sensitivity + specificity - 1)
on the validation predictions and is applied unchanged to the test predictions.
Every distinct validation score is a candidate, and a sample is called positive
when score >= threshold.
"""
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_curve


def youden_threshold(y, p) -> float:
    """NaN when y has only one class, because no threshold can be fitted."""
    y = np.asarray(y).astype(int)
    if y.min() == y.max():
        return float("nan")
    fpr, tpr, thresholds = roc_curve(y, p)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def add_thresholds(table: pd.DataFrame, y_val, p_val, y_test, p_test) -> pd.DataFrame:
    """Add n_pos_val, threshold, sensitivity and specificity to a per-label table.

    Row j of the table describes column j of the arrays, which are
    (samples, labels). Labels without an AUROC, or with one class in
    validation, get no threshold.
    """
    rows = []
    for j, auroc in enumerate(table["auroc"]):
        t = float("nan") if np.isnan(auroc) else youden_threshold(y_val[:, j], p_val[:, j])
        pos = np.asarray(y_test[:, j]) == 1
        called = np.asarray(p_test[:, j]) >= t
        rows.append({"n_pos_val": int(np.sum(y_val[:, j])), "threshold": t,
                     "sensitivity": np.nan if np.isnan(t) else called[pos].mean(),
                     "specificity": np.nan if np.isnan(t) else (~called[~pos]).mean()})
    return pd.concat([table, pd.DataFrame(rows, index=table.index)], axis=1)


def save_run(out_csv, table, labels, val, test, model=None) -> None:
    """Write <out_csv>, <run>_predictions.npz and, if model is given, <run>.pth.

    val and test are (ids, y, p): sample ids, 0/1 labels and scores, with one
    column per entry of labels.
    """
    table.to_csv(out_csv, index=False)
    arrays = {"labels": np.asarray(labels, dtype=str)}
    for split, (ids, y, p) in (("val", val), ("test", test)):
        arrays[f"{split}_ids"] = np.asarray(ids, dtype=str)
        arrays[f"{split}_y"] = np.asarray(y).astype(np.int8)
        arrays[f"{split}_p"] = np.asarray(p)
    np.savez_compressed(out_csv.with_name(f"{out_csv.stem}_predictions.npz"), **arrays)
    if model is not None:
        torch.save({"state_dict": model.state_dict()}, out_csv.with_suffix(".pth"))
