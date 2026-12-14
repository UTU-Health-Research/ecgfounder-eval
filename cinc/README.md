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
python cinc/run.py --dataset CPSC --model direct
python cinc/run.py --dataset CPSC --model ft     --budgets 100 500 1000 3000 6000 8000 10000 full
python cinc/run.py --dataset CPSC --model net1d  --budgets 100 500 1000 3000 6000 8000 10000 full
python cinc/run.py --dataset CPSC --model resnet --budgets 100 500 1000 3000 6000 8000 10000 full
```

`--dataset` can be `Chapman`, `CPSC`, `G12EC` or `PTB`. Budgets at or above the size of the training
pool are skipped. For Chapman, the paper's ResNet runs also used `20000 30000`.

## What it does

- **Datasets** (`prepare_data.py`): Chapman = Chapman-Shaoxing + Ningbo, CPSC = CPSC 2018 + extra,
  G12EC = Georgia, PTB = PTB + PTB-XL. Only recording headers are read.
  - Kept: adults (age ≥ 18) with sex recorded and at least one of 17 labels (SNOMED-CT codes).
  - SNOMED 164947007 (prolonged PR interval) counts as 1st degree AV block (270492004).
  - This gives 41,757 / 5,975 / 8,825 / 21,122 recordings; `run.py` then keeps only 500 Hz
    recordings (PTB: 21,033).
- **Split**: the recordings are shuffled with seed 42; the first min(2,000, 20 %) form the test set
  and the rest the training pool. Each budget is a random sample of the pool (seed 42).
- **Training**: random 10 s clips, BCE loss, Adam (no weight decay), batch 256, a fixed number of
  epochs and no validation set.
  - Fine-tuning runs 10 epochs at lr 1e-4. All 17 labels are known to ECGFounder, so each row of
    the new output layer starts from the matching pretrained row.
  - The scratch models run 30 epochs at lr 1e-3.
- **Evaluation**: overlapping 10 s patches with averaged predictions, and macro-AUROC over the labels
  present in the test set.

The rows of each CSV, and therefore the shuffled split, depend on the order in which the files are
read. The test sets are thus seeded and reproducible, but not record-for-record identical to the
paper's. `direct` on CPSC gives macro-AUROC 0.915 with the paper's record order and 0.911 with the
order produced here.
