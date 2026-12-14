## Data

Download the dataset from: https://physionet.org/content/echonext/1.1.1/

Extract the data. This will create a `echonext-a-dataset-for-detecting-echocardiogram-confirmed-structural-heart-disease-from-ecgs-1.1.1/` folder. The `echonext_metadata_100k.csv` file contains the metadata. The ECG waveforms are in the ".npy" files.

## Pretrained model

Download the 12-lead ECGFounder checkpoint from: https://huggingface.co/PKUDigitalHealth/ECGFounder and place in the `checkpoints/` folder.

## Fixed model for training from scratch

This creates a common random starting point for training ECGFounder's Net1D backbone from scratch.

```
>>> import torch
>>> import finetune_echonext
>>> model = finetune_echonext.get_model(1, "cuda")
>>> torch.save(model.state_dict(), "checkpoints/ECGFounder_blank.pt")
```

## Model training

Adjust the file path in `run_one.sh` to the location you extracted the EchoNext dataset (defaults to "data") and the location of the source code. See the `run_all.sh` script for examples how to train the baselines and how to finetune ECGFounder.
