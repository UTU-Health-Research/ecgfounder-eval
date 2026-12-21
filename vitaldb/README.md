# VitalDB intraoperative ECG (lead II)

## Data

1. Download the **VitalDB Arrhythmia Database** annotations from PhysioNet
   (https://physionet.org/content/vitaldb-arrhythmia/1.0.0/, open access) into
   `data/vitaldb/physionet/`, so that it contains `metadata.csv` and `Annotation_Files/`.
2. The waveforms (`SNUADC/ECG_II`, `SNUADC/ECG_V5`, 500 Hz) are downloaded case by case from
   VitalDB (https://vitaldb.net) by the `vitaldb` Python package when the windows are built.
   This needs internet access and takes a while for all 482 cases.

## Run

```bash
python vitaldb/build_windows.py          # -> data/vitaldb/windows.csv + windows/*.npz (47,741 windows)
python vitaldb/split.py                  # -> data/vitaldb/windows_split.csv
python vitaldb/run.py --model direct
python vitaldb/run.py --model ft     --budgets 100 500 1000 3000 full
python vitaldb/run.py --model net1d  --budgets 100 500 1000 3000 full
python vitaldb/run.py --model resnet --budgets 100 500 1000 3000 full
```

To test the pipeline first, use `build_windows.py --case-ids 1001 1002`.

## What it does

- **Windows** (`build_windows.py`): each case's annotated interval is cut into non-overlapping
  10 s windows.
  - Windows that contain noise, unclassifiable beats or beats flagged as poor signal quality are
    dropped.
  - Each remaining window is labelled with the rhythm that covers most of it, or N (normal sinus
    rhythm) if no other rhythm is present.
- **Classes** (`labels.py`): one label per window, from 9 classes.
  - Known: N, AFIB/AFL, VT, SVTA, MAT.
  - Novel: patterned ventricular ectopy (SR-mPVC-BT), patterned atrial ectopy (SR-mPAC-BT), AV block
    (AVB) and sinus node dysfunction (SND).
- **Split**:
  - The test set is 20 % of patients, chosen so that each class keeps about 20 % of its windows
    (seed 42).
  - The validation set is about 10 % of the training patients of each class.
  - The result is 34,151 / 4,021 / 9,569 train/validation/test windows.
  - Each training budget contains at least one window of every class.
- **Training**: lead II, 0.5–40 Hz band-pass filter, z-score normalisation, cross-entropy loss,
  Adam (weight decay 1e-5), batch 32, at most 50 epochs.
  - The learning rate is reduced when validation macro-AUROC plateaus. Early stopping uses
    patience 10, and the best validation epoch is kept.
  - Fine-tuning uses lr 1e-4. Each known row of the new output layer starts from the mean of
    ECGFounder's matching rows.
  - The scratch models use lr 1e-3.
- **Evaluation**: one-vs-rest AUROC, sensitivity and specificity per class. Classes with fewer than 10 test windows are not
  scored. For `direct`, a known class takes the maximum over its ECGFounder rows, and each novel
  class is scored as 1 − p(NORMAL ECG).

`direct` should give macro-AUROC 0.866 on known classes and 0.685 on novel classes.
