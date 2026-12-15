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

Each run writes a CSV of per-label test AUROC to `results/`.

## Setup

```bash
pip install -r requirements.txt          # install a CUDA build of PyTorch first if you have a GPU

# ECGFounder checkpoints (https://huggingface.co/PKUDigitalHealth/ECGFounder)
huggingface-cli download PKUDigitalHealth/ECGFounder 12_lead_ECGFounder.pth 1_lead_ECGFounder.pth --local-dir checkpoints
```

Run all commands from the repository root. Data go under `data/` and outputs under `results/`; both
are ignored by git. Every script accepts `--help`.

`common/net1d.py` is the ECGFounder Net1D network (MIT licence, see the file header).
