# ecgfounder-eval

Code for evaluating the ECG foundation model [ECGFounder](https://github.com/PKUDigitalHealth/ECGFounder)
at new sites, for labels it was trained on (known) and labels it was not (novel). It covers five
settings, each with its own folder and instructions:

| Folder | Data | Leads | Labels |
|---|---|---|---|
| [`pediatric/`](pediatric/README.md) | Zhengzhou pediatric ECG database (Figshare) | 12 | 29 known + 6 novel |
| [`cinc/`](cinc/README.md) | PhysioNet/CinC Challenge 2021: Chapman, CPSC, G12EC, PTB (adults) | 12 | 17 known |
| [`vitaldb/`](vitaldb/README.md) | VitalDB intraoperative ECG + VitalDB Arrhythmia Database | 1 (lead II) | 5 known + 4 novel |
| [`echonext/`](echonext/README.md) | EchoNext, structural heart disease (PhysioNet) | 12 | 1 novel |
| [`icentia/`](icentia/README.md) | Icentia11k ambulatory ECG (PhysioNet) | 1 (modified lead I) | 3 known |

For each setting, `run.py --model ...` compares:

- `direct`: ECGFounder evaluated as released, with no local training;
- `ft`: ECGFounder fine-tuned on a given number of local recordings (`--budgets`);
- `net1d` and `resnet`: the same Net1D architecture and an SE-ResNet1D, both trained from scratch.

Each run writes to `results/`:

- `<run>.csv`: per-label test AUROC, sensitivity and specificity. The decision threshold of each
  label maximises Youden's J (sensitivity + specificity − 1) on the validation set and is applied
  unchanged to the test set (`common/results.py`).
- `<run>_predictions.npz`: sample ids, labels and scores for the validation and test sets.
- `<run>.pth`: the trained weights, only with `--save-weights` (about 120 MB for Net1D models).

After the runs, `python make_tables.py` builds the supplementary tables (sensitivity and
specificity per label; AUROC difference between fine-tuning and training from scratch) in
`results/tables/`.

## Splits

This repository contains code only, no recordings or labels; get the data from the sources named in
each folder. The pediatric, VitalDB and Icentia11k patient splits are recreated by the code (seed 42).
EchoNext uses the split that comes with the dataset. For CinC, `cinc/split.py` makes a split with the
paper's method, but not the identical one (see `cinc/README.md`).

## Setup

```bash
pip install -r requirements.txt          # Python 3.12; install a CUDA build of PyTorch first if you have a GPU

# ECGFounder checkpoints (https://huggingface.co/PKUDigitalHealth/ECGFounder)
huggingface-cli download PKUDigitalHealth/ECGFounder 12_lead_ECGFounder.pth 1_lead_ECGFounder.pth --local-dir checkpoints
```

Run all commands from the repository root. Data go under `data/` and outputs under `results/`; both
are ignored by git. Every script accepts `--help`.

`common/net1d.py` is the ECGFounder Net1D network (MIT licence, see the file header).
