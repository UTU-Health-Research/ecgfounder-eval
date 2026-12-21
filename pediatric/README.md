# Pediatric 12-lead ECG

## Data

Download the pediatric ECG database from Figshare (https://doi.org/10.6084/m9.figshare.27078763) and
arrange it as:

```
data/pediatric/
  AttributesDictionary.csv
  ECGCode.csv
  Child_ecg/P00/P00001/P00001_E01.{hea,dat}  ...   (WFDB records, 500 Hz)
```

## Run

```bash
python pediatric/prepare_data.py                 # -> data/pediatric/labels.csv (12,334 12-lead recordings)
python pediatric/run.py --model direct
python pediatric/run.py --model ft     --budgets 100 500 1000 3000 full
python pediatric/run.py --model net1d  --budgets 100 500 1000 3000 full
python pediatric/run.py --model resnet --budgets 100 500 1000 3000 full
```

Use `--records-dir` if the WFDB records are stored elsewhere.

## What it does

- **Labels** (`labels.py`): 35 labels read from the diagnosis text. 29 are known to ECGFounder,
  each tied to a row of its 150-label output; 6 are novel. Only labels with at least 100 positive
  recordings are used.
- **Split**: by patient, 72/8/20 % train/validation/test, seed 42. Recordings with none of the
  35 labels are dropped. The result is 8,649 / 957 / 2,421 recordings. Training subsets of each
  budget are drawn from the training set with seed 42.
- **Training**: random 10 s clips, Adam (weight decay 1e-5), batch 32, at most 50 epochs. The
  learning rate is reduced when validation macro-AUROC plateaus. Early stopping uses patience 10,
  and the best validation epoch is kept.
  - Fine-tuning uses lr 1e-4. The known rows of the new output layer are copied from ECGFounder's
    pretrained rows.
  - The scratch models use lr 1e-3.
- **Evaluation**: AUROC, sensitivity and specificity per label. Each test recording is covered by overlapping 10 s patches and the predictions
  are averaged. For `direct`, each novel label is scored as 1 − p(NORMAL ECG).

`direct` should give macro-AUROC 0.811 on known labels and 0.536 on novel labels. Training runs vary
slightly between GPUs.
