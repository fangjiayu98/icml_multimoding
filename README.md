# FRST

This package contains the model implementation, processed benchmark inputs, and final checkpoints for **Full-State Robust Semantic Transport (FRST)**.

## Setup

Python 3.10 or newer is recommended.

```bash
pip install -r requirements.txt
```

Install the CUDA build of PyTorch from the official PyTorch instructions when GPU evaluation is required.

## One-command evaluation

Linux and macOS:

```bash
bash run.sh
```

Windows PowerShell:

```powershell
.\run.ps1
```

The command evaluates all six datasets with seeds 1, 7, and 42. Per-run normalized MAE and MSE are printed, and their mean and sample standard deviation are saved to `results.json`.

## Selected evaluation

```bash
python evaluate.py --dataset houston --seed 7
python evaluate.py --dataset synthetic,traffic_news --seed 1,42 --device cuda
```

Available datasets are `synthetic`, `traffic_public`, `traffic_news`, `houston`, `new_york`, and `san_francisco`.

## Package layout

```text
FRST-Reproducible-Code/
├── checkpoints/        # final checkpoints for three seeds per dataset
├── data/               # processed numerical and semantic inputs
├── frst/               # model and dataset implementation
├── evaluate.py         # evaluation entry point
├── run.sh              # one-command Unix entry point
├── run.ps1             # one-command Windows entry point
└── requirements.txt
```

Each NPZ file contains the numerical target, semantic embeddings, numerical and report timestamps, and window configuration. `ForecastWindows` applies the chronological split and constructs the inputs expected by FRST. Checkpoints are organized as `checkpoints/<dataset>/seed<seed>/best_model.pt`.
