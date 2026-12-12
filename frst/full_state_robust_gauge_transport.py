from __future__ import annotations

import torch
from torch import nn

from .full_state_robust_event_transport import FullStateRobustEventTransport


class FullStateRobustGaugeTransport(FullStateRobustEventTransport):
    """Gauge-equivariant robust identification in the complete event state."""

    new_prefixes = (
        "gauge_score.", "semantic_redundancy.", "system_key.",
        "system_prior.", "system_ridge_raw",
    )

    def __init__(self, *args: object, **kwargs: object) -> None:
        super().__init__(*args, **kwargs)
        width = self.numeric_encoder[1].out_features
        text_dim = int(kwargs.get("text_dim", 128))
        self.gauge_score = nn.Sequential(
            nn.LayerNorm(12), nn.Linear(12, 32), nn.SiLU(), nn.Linear(32, 1),
        )
        self.semantic_redundancy = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.GELU(),
            nn.Linear(width, text_dim, bias=False),
        )
        self.gauge_score.apply(self._init)
        self.semantic_redundancy.apply(self._init)
        nn.init.zeros_(self.gauge_score[-1].weight)
        nn.init.zeros_(self.gauge_score[-1].bias)
        nn.init.zeros_(self.semantic_redundancy[-1].weight)

    def _gauge(self, values: torch.Tensor, text: torch.Tensor,
               available: torch.Tensor, time_features: torch.Tensor | None):
        batch = values.size(0)
        patches = values.reshape(batch, self.history_tokens, self.patch)
        means = patches.mean(-1); deviations = patches.std(-1, unbiased=False)
        global_center = values.mean(1, keepdim=True)
        global_scale = values.std(1, unbiased=False, keepdim=True).clamp_min(1e-4)
        invariant_mean = (means - global_center) / global_scale
        invariant_scale = deviations / global_scale
        differences = torch.nn.functional.pad(
            invariant_mean[:, 1:] - invariant_mean[:, :-1], (1, 0)
        )
        history_text = text[:, :self.history].reshape(
            batch, self.history_tokens, self.patch, -1
        )
        history_mask = available[:, :self.history].reshape(
            batch, self.history_tokens, self.patch
        ).to(text.dtype)
        text_energy = (
            history_text.square().mean(-1).sqrt() * history_mask
        ).sum(-1) / history_mask.sum(-1).clamp_min(1.)
        text_present = history_mask.any(-1).to(text.dtype)
        if time_features is None:
            time_rows = values.new_zeros(batch, self.history_tokens, 6)
        else:
            time_rows = time_features[:, :self.history].reshape(
                batch, self.history_tokens, self.patch, 6
            ).mean(2)
        position = torch.linspace(
            -1., 0., self.history_tokens, device=values.device, dtype=values.dtype
        ).view(1, -1).expand(batch, -1)
        features = torch.cat([
            invariant_mean.unsqueeze(-1), invariant_scale.log1p().unsqueeze(-1),
            differences.unsqueeze(-1), position.unsqueeze(-1), time_rows,
            text_energy.unsqueeze(-1), text_present.unsqueeze(-1),
        ], -1)
        weights = torch.softmax(self.gauge_score(features).squeeze(-1), -1)
        center = (weights * means).sum(1, keepdim=True)
        scale = (weights * (
            deviations.square() + (means - center).square()
        )).sum(1, keepdim=True).add(1e-4).sqrt()
        return center, scale, weights

    def _innovation_text(
        self, normalized: torch.Tensor, text: torch.Tensor,
        available: torch.Tensor, time_features: torch.Tensor | None,
    ):
        batch = normalized.size(0)
        history_numeric = self.numeric_encoder(
            normalized.reshape(batch, self.history_tokens, self.patch)
        )
        if time_features is None:
            future_reference = history_numeric[:, -1:].expand(
                -1, self.future_tokens, -1
            )
        else:
            rows = time_features.reshape(
                batch, self.history_tokens + self.future_tokens, self.patch, 6
            ).mean(2)
            similarity = torch.einsum(
                "bfd,bhd->bfh", rows[:, self.history_tokens:, :2],
                rows[:, :self.history_tokens, :2],
            )
            weights = torch.softmax(64. * similarity, -1)
            future_reference = torch.einsum(
                "bfh,bhw->bfw", weights, history_numeric
            )
        reference = torch.cat([history_numeric, future_reference], 1)
        redundant = self.semantic_redundancy(reference).repeat_interleave(
            self.patch, 1
        )
        innovation = (text - redundant) * available.unsqueeze(-1).to(text.dtype)
        return innovation, redundant, history_numeric

    def forward(
        self, history: torch.Tensor, text: torch.Tensor,
        report_age: torch.Tensor | None = None,
        text_available: torch.Tensor | None = None,
        time_features: torch.Tensor | None = None,
        return_aux: bool = False,
    ):
        if text_available is None:
            text_available = text.abs().sum(-1).ne(0)
        values = history[..., 0]
        center, scale, weights = self._gauge(
            values, text, text_available, time_features
        )
        normalized = (values - center) / scale
        innovation, redundant, numeric = self._innovation_text(
            normalized, text, text_available, time_features
        )
        output = super().forward(
            normalized.unsqueeze(-1), innovation, report_age,
            text_available=text_available, time_features=time_features,
            return_aux=return_aux,
        )
        if return_aux:
            normalized_forecast, aux = output
        else:
            normalized_forecast, aux = output, None
        forecast = center + scale * normalized_forecast
        if aux is None:
            return forecast
        history_mask = text_available[:, :self.history].unsqueeze(-1).to(text.dtype)
        reconstruction = (
            (redundant[:, :self.history] - text[:, :self.history].detach()).square()
            * history_mask
        ).sum() / (history_mask.sum().clamp_min(1.) * text.size(-1))
        aux["semantic_redundancy_loss"] = reconstruction
        aux["semantic_innovation_energy"] = innovation.square().mean().sqrt()
        aux["gauge_entropy"] = -(
            weights * weights.clamp_min(1e-8).log()
        ).sum(1).mean()
        aux["gauge_center"] = center.mean()
        aux["gauge_scale"] = scale.mean()
        return forecast, aux
