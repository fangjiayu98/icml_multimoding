from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class ForecastWindows(Dataset):
    """Chronological forecasting windows stored in the released NPZ format."""

    def __init__(self, path: str | Path, split: str = "test", age_scale: float = 6.0):
        raw = np.load(Path(path))
        self.target = raw["target"].astype(np.float32)
        self.text = raw["text"].astype(np.float32)
        self.timestamps = raw["timestamp"].astype("datetime64[m]")
        self.report_timestamps = raw["report_timestamp"].astype("datetime64[m]")
        self.seq_len = int(raw["seq_len"])
        self.context = int(raw["context"])
        self.stride = int(raw["stride"])
        self.age_scale = float(age_scale)

        train_ratio = float(raw["train_ratio"]) if "train_ratio" in raw else 0.8
        validation_ratio = (
            float(raw["validation_ratio"]) if "validation_ratio" in raw else 0.1
        )
        n = len(self.target)
        train_end = int(train_ratio * n)
        validation_end = int((train_ratio + validation_ratio) * n)
        self.mean = float(self.target[:train_end].mean())
        self.std = float(self.target[:train_end].std())

        starts = np.arange(0, n - self.seq_len + 1, self.stride, dtype=np.int64)
        origins = starts + self.context
        ends = starts + self.seq_len
        if split == "train":
            keep = ends <= train_end
        elif split == "validation":
            keep = (origins >= train_end) & (ends <= validation_end)
        elif split == "test":
            keep = (origins >= validation_end) & (ends <= n)
        else:
            raise ValueError("split must be train, validation, or test")
        self.starts = starts[keep]

        day = self.timestamps.astype("datetime64[D]")
        minute = (self.timestamps - day).astype("timedelta64[m]").astype(np.float32)
        weekday = (day.astype(np.int64) + 3) % 7
        self.time_features = np.stack(
            [
                np.sin(2 * np.pi * minute / 1440.0),
                np.cos(2 * np.pi * minute / 1440.0),
                np.sin(2 * np.pi * weekday / 7.0),
                np.cos(2 * np.pi * weekday / 7.0),
                np.zeros_like(minute),
                np.zeros_like(minute),
            ],
            axis=1,
        ).astype(np.float32)

    def __len__(self) -> int:
        return len(self.starts)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        start = int(self.starts[index])
        end = start + self.seq_len
        origin = start + self.context
        origin_timestamp = self.timestamps[origin]
        reports = self.report_timestamps[start:end]
        available = reports <= origin_timestamp

        text = self.text[start:end].copy()
        text[~available] = 0.0
        age_hours = (
            (origin_timestamp - reports) / np.timedelta64(1, "m") / 60.0
        ).astype(np.float32)
        report_age = np.zeros(self.seq_len, dtype=np.float32)
        report_age[available] = (
            np.clip(age_hours[available], 0.0, self.age_scale) / self.age_scale
        )
        normalized = (self.target[start:end] - self.mean) / self.std
        return {
            "history": torch.from_numpy(normalized[: self.context, None]),
            "future": torch.from_numpy(normalized[self.context :]),
            "text": torch.from_numpy(text),
            "time_features": torch.from_numpy(self.time_features[start:end]),
            "report_age": torch.from_numpy(report_age),
            "text_available": torch.from_numpy(available),
        }

