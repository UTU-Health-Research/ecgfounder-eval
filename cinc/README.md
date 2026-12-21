# PhysioNet/CinC Challenge 2021 (adults, 12-lead)

## Data

Download the Challenge 2021 training data (open access, version 1.0.3) from
https://physionet.org/content/challenge-2021/1.0.3/, e.g.

```bash
wget -r -N -c -np https://physionet.org/files/challenge-2021/1.0.3/training/
```

and point `--root` at the `training/` folder (containing `chapman_shaoxing/`, `ningbo/`,
`cpsc_2018/`, `cpsc_2018_extra/`, `georgia/`, `ptb/`, `ptb-xl/`, ...).

## Run

```bash
python cinc/prepare_data.py --root path/to/challenge-2021/1.0.3/training   # -> data/cinc/{Chapman,CPSC,G12EC,PTB}.csv
python cinc/split.py                  # -> data/cinc/splits/{Chapman,CPSC,G12EC,PTB}.csv
python cinc/find_duplicates.py        # -> data/cinc/test_exclusions.csv
python cinc/run.py --dataset CPSC --model direct
python cinc/run.py --dataset CPSC --model ft     --budgets 100 500 1000 3000 full
python cinc/run.py --dataset CPSC --model net1d  --budgets 100 500 1000 3000 full
python cinc/run.py --dataset CPSC --model resnet --budgets 100 500 1000 3000 full
```

`--dataset` can be `Chapman`, `CPSC`, `G12EC` or `PTB`. Results go to `results/cinc/<dataset>/`.

## What it does

- **Datasets** (`prepare_data.py`): Chapman = Chapman-Shaoxing + Ningbo, CPSC = CPSC 2018 + extra,
  G12EC = Georgia, PTB = PTB + PTB-XL. Only recording headers are read.
  - Kept: adults (age ≥ 18) with sex recorded and at least one of 17 labels (SNOMED-CT codes).
  - SNOMED 164947007 (prolonged PR interval) counts as 1st degree AV block (270492004).
  - Only 500 Hz recordings are used: 41,757 / 5,975 / 8,825 / 21,033 recordings.
- **Split** (`split.py`): 72/8/20 % train/validation/test by recording, stratified on the 17 labels
  (seed 42). The result depends on the order in which the recordings are listed, so it is not
  identical to the paper's split. To use another split, put its files (columns `record`, `split`) in
  `data/cinc/splits/`; `split.py` keeps existing files.
  A label is evaluated if it has at least 5 positives in the dataset.
- **Duplicates**: some recordings occur more than once under different names, and copies can fall in
  different splits. Test recordings that copy a training or validation recording, and repeats within
  the test set, are left out. In the paper: 10 of 8,353 (Chapman), 164 of 1,192 (CPSC), 36 of 1,784 (G12EC) and 9
  of 4,219 (PTB). `find_duplicates.py` finds them by comparing the raw signals.
  Training and validation sets are unchanged.
- **Subsets**: each budget is a random sample of the training set (seed 42).
- **Training**: one random 10 s clip per recording and epoch, z-score normalisation per recording,
  BCE loss, Adam (weight decay 1e-5), batch 32, at most 50 epochs.
  - The learning rate is reduced when validation macro-AUROC plateaus. Early stopping uses
    patience 10, and the best validation epoch is kept.
  - Fine-tuning uses lr 1e-4 (reduced ×0.1 after 3 epochs without improvement; training stops
    below 1e-5). All 17 labels are known to ECGFounder, so each row of the new output layer
    starts from the matching pretrained row.
  - The scratch models use lr 1e-3 (reduced ×0.5 after 5 epochs; training stops below 1e-6).
- **Evaluation**: predictions averaged over sliding 10 s windows (overlap 256 samples) covering the
  whole recording, for validation and test. Reported per label: AUROC, sensitivity and specificity.
  `run.py` prints macro-AUROC over all evaluated labels, and over those with at least 10 test positives (this differs only for CPSC).

Test macro-AUROC in the paper over all evaluated labels (CPSC: 13, PTB: 16, others: 17):

| Model | Chapman | CPSC | G12EC | PTB |
|---|---|---|---|---|
| `direct` | 0.950 | 0.887 | 0.938 | 0.937 |
| `ft` 100 | 0.958 | 0.860 | 0.942 | 0.941 |
| `ft` 500 | 0.962 | 0.871 | 0.949 | 0.953 |
| `ft` 1000 | 0.964 | 0.903 | 0.951 | 0.958 |
| `ft` 3000 | 0.972 | 0.950 | 0.954 | 0.965 |
| `ft` full | 0.980 | 0.944 | 0.955 | 0.976 |
| `net1d` 100 | 0.759 | 0.708 | 0.747 | 0.717 |
| `net1d` 500 | 0.846 | 0.809 | 0.820 | 0.837 |
| `net1d` 1000 | 0.877 | 0.879 | 0.854 | 0.890 |
| `net1d` 3000 | 0.935 | 0.932 | 0.906 | 0.937 |
| `net1d` full | 0.972 | 0.940 | 0.929 | 0.964 |
| `resnet` 100 | 0.714 | 0.681 | 0.742 | 0.728 |
| `resnet` 500 | 0.857 | 0.783 | 0.828 | 0.844 |
| `resnet` 1000 | 0.895 | 0.852 | 0.869 | 0.874 |
| `resnet` 3000 | 0.941 | 0.902 | 0.903 | 0.935 |
| `resnet` full | 0.976 | 0.914 | 0.929 | 0.967 |

CPSC with at least 10 test positives (8 labels): `direct` 0.919, `ft` 100 0.936, `ft` full 0.967.
Results will differ slightly with a newly made split.
