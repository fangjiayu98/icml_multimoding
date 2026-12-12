from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from frst import FRST
from frst.dataset import ForecastWindows


DATASETS = (
    "synthetic",
    "traffic_public",
    "traffic_news",
    "houston",
    "new_york",
    "san_francisco",
)
SEEDS = (1, 7, 42)


def load_model(data_path: Path, checkpoint: Path, device: torch.device) -> FRST:
    raw = np.load(data_path)
    context = int(raw["context"])
    horizon = int(raw["seq_len"]) - context
    model = FRST(
        history=context,
        horizon=horizon,
        text_dim=int(raw["text"].shape[-1]),
        ablation="full",
        contextual_numeric_memory=False,
        temporal_retrieval=False,
        native_destationary_base=True,
    ).to(device)
    state = torch.load(checkpoint, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


@torch.inference_mode()
def evaluate(model: FRST, loader: DataLoader, device: torch.device) -> dict[str, float]:
    absolute = 0.0
    squared = 0.0
    count = 0
    for batch in loader:
        target = batch["future"].to(device)
        prediction = model(
            batch["history"].to(device),
            batch["text"].to(device),
            batch["report_age"].to(device),
            text_available=batch["text_available"].to(device),
            time_features=batch["time_features"].to(device),
        )
        error = prediction - target
        absolute += float(error.abs().sum())
        squared += float(error.square().sum())
        count += error.numel()
    return {"mae": absolute / count, "mse": squared / count}


def parse_selection(value: str, choices: tuple) -> list:
    if value == "all":
        return list(choices)
    selected = [type(choices[0])(item.strip()) for item in value.split(",")]
    unknown = sorted(set(selected) - set(choices))
    if unknown:
        raise ValueError(f"unknown selection: {unknown}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FRST checkpoints.")
    parser.add_argument("--dataset", default="all")
    parser.add_argument("--seed", default="all")
    parser.add_argument("--batch-size", type=int, default=12)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("results.json"))
    args = parser.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    datasets = parse_selection(args.dataset, DATASETS)
    seeds = parse_selection(args.seed, SEEDS)
    root = Path(__file__).resolve().parent

    records: dict[str, dict[str, dict[str, float]]] = {}
    for dataset_name in datasets:
        data_path = root / "data" / f"{dataset_name}.npz"
        test_set = ForecastWindows(data_path, split="test")
        loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
        records[dataset_name] = {}
        for seed in seeds:
            checkpoint = root / "checkpoints" / dataset_name / f"seed{seed}" / "best_model.pt"
            model = load_model(data_path, checkpoint, device)
            metrics = evaluate(model, loader, device)
            records[dataset_name][str(seed)] = metrics
            print(f"{dataset_name:15s} seed={seed:2d}  MAE={metrics['mae']:.6f}  MSE={metrics['mse']:.6f}")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    summary = {}
    for dataset_name, seed_records in records.items():
        summary[dataset_name] = {}
        for metric in ("mae", "mse"):
            values = np.asarray([item[metric] for item in seed_records.values()])
            summary[dataset_name][metric] = {
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            }
    result = {"device": str(device), "runs": records, "summary": summary}
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Saved results to {args.output}")


if __name__ == "__main__":
    main()

