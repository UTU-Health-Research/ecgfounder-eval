# Icentia11k: ambulatory rhythm (single lead)

## Data

Download **Icentia11k** 1.0 from PhysioNet
(https://physionet.org/content/icentia11k-continuous-ecg/1.0/, open access, CC BY-NC-SA 4.0). The
ZIP file is 188 GB and the extracted dataset 1.1 TB, in 11 parts (`p00/` to `p10/`) of 1,000 patients
each.

To save disk space, download and process one part at a time, then delete it:

```bash
wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" -P raw https://physionet.org/files/icentia11k-continuous-ecg/1.0/p00/
python icentia/build_windows.py --root raw --parts p00
```

## Run

```bash
python icentia/build_windows.py --root path/to/icentia11k-continuous-ecg/1.0   # all parts; about 52 GB of windows
python icentia/run.py --model direct
python icentia/run.py --model ft     --budgets 100 500 1000 3000 20000 40000 200000
python icentia/run.py --model net1d  --budgets 100 500 1000 3000 20000 40000 200000
python icentia/run.py --model resnet --budgets 100 500 1000 3000 20000 40000 200000
```

`run.py` uses whichever parts have been processed. The paper uses all 11.

## What it does

- **Split**: 80/10/10 % of the 11,000 patients for training/validation/test (seed 42).
- **Windows** (`build_windows.py`): 10 windows of 10 s at random positions in each recording
  (about 70 min).
- **Labels**: normal sinus rhythm (NSR), atrial fibrillation (AFIB) and atrial flutter (AFL), all
  known to ECGFounder.
  - A window is positive for every rhythm that occurs in it, so it can have more than one label.
    Windows with none of the three are dropped.
  - A rhythm is taken to last until the next one starts. The dataset's end markers are not used.
- **Subsets**: each training budget, and the 50,000 validation windows, are shared between the labels
  in proportion to their frequency, and cover as many patients as possible. All test windows are used.
- **Preprocessing**: 60 Hz notch filter, 0.67–40 Hz band-pass filter, subtraction of a 0.4 s running
  median, resampling from 250 to 500 Hz, z-score normalisation.
- **Training**: BCE loss, Adam (weight decay 1e-5), batch 64.
  - The learning rate is reduced when validation macro-AUROC plateaus. Early stopping uses
    patience 10, and the best validation epoch is kept.
  - Fine-tuning uses lr 1e-4 and at most 20 epochs. Each row of the new output layer starts from the
    matching pretrained row.
  - The scratch models use lr 1e-3 and at most 50 epochs.
- **Evaluation**: AUROC, sensitivity and specificity per label, and macro-AUROC. `direct` reads
  ECGFounder's matching outputs.

Test macro-AUROC reported in the paper (515,357 test windows):

| Model | 100 | 500 | 1000 | 3000 | 20000 | 40000 | 200000 |
|---|---|---|---|---|---|---|---|
| `ft` | 0.976 | 0.980 | 0.985 | 0.986 | 0.988 | 0.989 | 0.991 |
| `net1d` | 0.563 | 0.613 | 0.764 | 0.951 | 0.975 | 0.982 | 0.978 |
| `resnet` | 0.622 | 0.882 | 0.954 | 0.969 | 0.982 | 0.985 | 0.988 |

`direct`: 0.951. The window positions and subsets drawn here are seeded, but they are not the ones
used for the paper, so results will differ slightly. The patient split is the same.
