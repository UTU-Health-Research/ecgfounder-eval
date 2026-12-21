"""
Build the paper's supplementary tables from the files written by the run.py
scripts, for the runs that are present in results/.

    python make_tables.py

Writes to results/tables/:
  sensitivity_specificity.csv  Sensitivity and specificity per label at the
      largest training budget, with the validation-set threshold (Table B1).
  auroc_difference.csv         AUROC of fine-tuned ECGFounder minus that of the
      better scratch model, chosen per label and budget, on known labels
      (Table C1).
Each dataset ends with a row of means over its labels.
"""
import argparse
from pathlib import Path

import pandas as pd

# dataset -> (folder in results/, largest budget)
DATASETS = {
    "ZU pECG": ("pediatric", "full"),
    "VitalDB": ("vitaldb", "full"),
    "Chapman": ("cinc/Chapman", "full"),
    "CPSC": ("cinc/CPSC", "full"),
    "G12EC": ("cinc/G12EC", "full"),
    "PTB": ("cinc/PTB", "full"),
    "EchoNext": ("echonext", "full"),
    "Icentia11k": ("icentia", "200000"),
}
MODELS = ["direct", "ft", "resnet", "net1d"]
BUDGETS = ["100", "500", "1000", "3000"]
KEYS = ["dataset", "subset", "label"]
MIN_POSITIVES = 10           # labels with fewer validation or test positives are flagged


def read_runs(root: Path) -> pd.DataFrame:
    """All results as one table: a row per dataset, model, budget and label."""
    runs = []
    for dataset, (folder, largest) in DATASETS.items():
        for model in MODELS:
            for budget in [None] if model == "direct" else [*BUDGETS, largest]:
                f = root / folder / (f"{model}.csv" if budget is None else f"{model}_{budget}.csv")
                if f.exists():
                    size = "full" if budget in (None, largest) else budget
                    runs.append(pd.read_csv(f).assign(dataset=dataset, model=model, size=size))
    if not runs:
        raise SystemExit(f"no results found in {root}")
    return pd.concat(runs, ignore_index=True)


def with_means(table: pd.DataFrame, columns) -> pd.DataFrame:
    """Append the mean over the labels to every dataset and subset."""
    parts = []
    for (dataset, subset), group in table.groupby(["dataset", "subset"], sort=False):
        mean = {"dataset": dataset, "subset": subset, "label": f"Mean ({len(group)} labels)"}
        parts += [group, pd.DataFrame([{**mean, **group[columns].mean()}])]
    return pd.concat(parts, ignore_index=True)


def sensitivity_specificity(runs):
    runs = runs[runs["size"] == "full"]
    out = runs.drop_duplicates(KEYS)[[*KEYS, "n_pos", "n_pos_val"]]
    columns = []
    for model in MODELS:
        part = runs.loc[runs["model"] == model, [*KEYS, "sensitivity", "specificity"]]
        part = part.rename(columns={c: f"{model}_{c}" for c in ("sensitivity", "specificity")})
        columns += list(part.columns[len(KEYS):])
        out = out.merge(part, on=KEYS, how="left")
    few = out[["n_pos", "n_pos_val"]].min(axis=1) < MIN_POSITIVES
    out.insert(len(KEYS) + 2, "few_positives", few)
    return with_means(out, columns)


def auroc_difference(runs):
    runs = runs[(runs["subset"] == "KNOWN") & (runs["model"] != "direct")]
    out = runs.drop_duplicates(KEYS)[[*KEYS, "n_pos"]]
    sizes = [*BUDGETS, "full"]
    for size in sizes:
        auroc = runs[runs["size"] == size].pivot(index=KEYS, columns="model", values="auroc")
        auroc = auroc.reindex(columns=MODELS[1:])
        # only where all three models have been run
        best = auroc[["resnet", "net1d"]].max(axis=1, skipna=False)
        out = out.merge((auroc["ft"] - best).rename(size).reset_index(), on=KEYS, how="left")
    out["mean"] = out[sizes].mean(axis=1, skipna=False)
    return with_means(out, [*sizes, "mean"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--results-dir", type=Path, default=Path("results"))
    args = ap.parse_args()

    runs = read_runs(args.results_dir)
    out_dir = args.results_dir / "tables"
    out_dir.mkdir(exist_ok=True)
    for name, build in (("sensitivity_specificity", sensitivity_specificity),
                        ("auroc_difference", auroc_difference)):
        table = build(runs)
        table.to_csv(out_dir / f"{name}.csv", index=False, float_format="%.4f")
        print(f"{len(table)} rows -> {out_dir / name}.csv")


if __name__ == "__main__":
    main()
