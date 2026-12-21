# EchoNext: structural heart disease (12-lead)

## Data

Request access to **EchoNext** 1.1.1 on PhysioNet (https://physionet.org/content/echonext/1.1.1/,
restricted access) and place these files in `data/echonext/`, or point `--data-dir` at the folder
that contains them:

```
echonext_metadata_100k.csv
EchoNext_train_waveforms.npy
EchoNext_val_waveforms.npy
EchoNext_test_waveforms.npy
```

## Run

```bash
python echonext/run.py --model direct
python echonext/run.py --model ft     --budgets 100 500 1000 3000 full
python echonext/run.py --model net1d  --budgets 100 500 1000 3000 full
python echonext/run.py --model resnet --budgets 100 500 1000 3000 full
```

## What it does

- **Label**: moderate or greater structural heart disease on echocardiography
  (`shd_moderate_or_greater_flag`), one binary label that ECGFounder was not trained on (novel).
- **Split**: the dataset's own split, 72,475 / 4,626 / 5,442 train/validation/test recordings.
  - Only the first 1,000 validation recordings are used, to select the epoch and the decision
    threshold.
  - Each training budget keeps the class balance of the full training set. `--seed` controls the
    subset, the initialisation and the shuffling.
- **Preprocessing**: 50 Hz notch filter, 0.67–40 Hz band-pass filter, subtraction of a 0.4 s running
  median, resampling from 250 to 500 Hz, z-score normalisation. Recordings are already 10 s long.
- **Training**: BCE loss, Adam (weight decay 1e-5), batch 256. Training stops early on validation
  AUROC, and the best validation epoch is kept. The first epochs (burn-in) are never selected.

  | Model | Learning rate | Max. epochs | Burn-in | Patience |
  |---|---|---|---|---|
  | `ft` | 1e-4 | 60 | 1 | 2 |
  | `net1d` | 3e-3 | 100 | 4 | 2 |
  | `net1d`, budget ≤ 100 | 5e-4 | 100 | 4 | 5 |
  | `resnet` | 3e-3 | 100 | 4 | 2 |

  - Fine-tuning starts from a randomly initialised output layer.
  - `ft` and `net1d` use dropout 0.2.
- **Evaluation**: AUROC, sensitivity and specificity on the full test set. `direct` scores the label as 1 − p(NORMAL ECG).

Test AUROC reported in the paper:

| Model | 100 | 500 | 1000 | 3000 | full |
|---|---|---|---|---|---|
| `ft` | 0.792 | 0.783 | 0.807 | 0.813 | 0.833 |
| `net1d` | 0.720 | 0.743 | 0.774 | 0.772 | 0.820 |
| `resnet` | 0.713 | 0.763 | 0.761 | 0.805 | 0.825 |

`direct`: 0.736. Trained models will not match these values exactly, because the paper's initial
weights are not fixed by the seed here.
