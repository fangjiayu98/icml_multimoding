from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class _DestationaryAttention(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.heads = heads
        self.head_width = width // heads
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.dropout = nn.Dropout(dropout)

    def forward(self, query: torch.Tensor, key: torch.Tensor,
                value: torch.Tensor, tau: torch.Tensor | None = None,
                delta: torch.Tensor | None = None,
                causal: bool = False) -> torch.Tensor:
        batch, q_len, width = query.shape
        k_len = key.size(1)
        q = self.query(query).reshape(
            batch, q_len, self.heads, self.head_width
        )
        k = self.key(key).reshape(
            batch, k_len, self.heads, self.head_width
        )
        v = self.value(value).reshape(
            batch, k_len, self.heads, self.head_width
        )
        scores = torch.einsum("blhd,bshd->bhls", q, k)
        if tau is not None:
            scores = scores * tau[:, None, None, None]
        if delta is not None:
            scores = scores + delta[:, None, None, :]
        scores = scores / self.head_width ** .5
        if causal:
            mask = torch.ones(
                q_len, k_len, dtype=torch.bool, device=query.device
            ).triu(1)
            scores = scores.masked_fill(mask[None, None], float("-inf"))
        weights = self.dropout(torch.softmax(scores, dim=-1))
        output = torch.einsum("bhls,bshd->blhd", weights, v)
        return self.output(output.reshape(batch, q_len, width))


class _DestationaryEncoderBlock(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.attention = _DestationaryAttention(width, heads, dropout)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.conv1 = nn.Conv1d(width, 4 * width, kernel_size=1)
        self.conv2 = nn.Conv1d(4 * width, width, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, state: torch.Tensor, tau: torch.Tensor,
                delta: torch.Tensor) -> torch.Tensor:
        state = state + self.dropout(self.attention(
            state, state, state, tau=tau, delta=delta
        ))
        state = self.norm1(state)
        update = self.dropout(F.gelu(
            self.conv1(state.transpose(1, 2))
        ))
        update = self.dropout(self.conv2(update).transpose(1, 2))
        return self.norm2(state + update)


class _DestationaryDecoderBlock(nn.Module):
    def __init__(self, width: int, heads: int, dropout: float) -> None:
        super().__init__()
        self.self_attention = _DestationaryAttention(width, heads, dropout)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)
        self.cross_attention = _DestationaryAttention(width, heads, dropout)
        self.norm3 = nn.LayerNorm(width)
        self.conv1 = nn.Conv1d(width, 4 * width, kernel_size=1)
        self.conv2 = nn.Conv1d(4 * width, width, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, state: torch.Tensor, memory: torch.Tensor,
                tau: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        state = state + self.dropout(self.self_attention(
            state, state, state, tau=tau, causal=True
        ))
        state = self.norm1(state)
        state = state + self.dropout(self.cross_attention(
            state, memory, memory, tau=tau, delta=delta
        ))
        state = self.norm2(state)
        update = self.dropout(F.gelu(
            self.conv1(state.transpose(1, 2))
        ))
        update = self.dropout(self.conv2(update).transpose(1, 2))
        return self.norm3(state + update)


class _StationarityProjector(nn.Module):
    def __init__(self, history: int, output: int) -> None:
        super().__init__()
        self.series = nn.Conv1d(
            history, 1, kernel_size=3, padding=1,
            padding_mode="circular", bias=False,
        )
        self.network = nn.Sequential(
            nn.Linear(2, 256), nn.ReLU(),
            nn.Linear(256, 256), nn.ReLU(),
            nn.Linear(256, output, bias=False),
        )

    def forward(self, series: torch.Tensor,
                statistic: torch.Tensor) -> torch.Tensor:
        compressed = self.series(series).squeeze(1)
        return self.network(torch.cat([
            compressed, statistic.squeeze(1),
        ], -1))


class FullStateRobustEventTransport(nn.Module):
    """Robust system identification directly in the learned event state."""

    def __init__(self, history: int, horizon: int, text_dim: int = 128,
                 patch: int = 6, width: int = 64, rank: int = 24,
                 ablation: str = "full",
                 contextual_numeric_memory: bool = False,
                 temporal_retrieval: bool = False,
                 native_destationary_base: bool = False,
                 **_: object) -> None:
        super().__init__()
        if history % patch or horizon % patch:
            raise ValueError("history and horizon must be divisible by patch")
        allowed_ablations = {
            "full", "no_text", "no_local_coordinate",
            "no_semantic_content", "no_event_presence",
            "no_response_dynamics", "no_reliability_certificate",
            "no_numeric_rollout", "no_low_rank_transport",
            "no_contextual_numeric_memory",
            "no_temporal_retrieval",
            "no_system_identification",
            "no_robust_weighting",
        }
        if ablation not in allowed_ablations:
            raise ValueError(f"unsupported final-model ablation: {ablation}")
        self.history, self.horizon, self.patch = history, horizon, patch
        self.history_tokens, self.future_tokens = history // patch, horizon // patch
        self.response_modes = 6
        self.ablation, self.use_text = ablation, ablation != "no_text"
        self.contextual_numeric_memory = contextual_numeric_memory
        self.temporal_retrieval = temporal_retrieval
        self.native_destationary_base = native_destationary_base
        self.coordinate_gate_override: float | None = None
        self.coordinate_shift_strength = 0.0
        self.trend_kernel = min(25, history if history % 2 else history - 1)
        self.phase = nn.Parameter(torch.zeros(1, self.future_tokens, width))
        self.control_scale_raw = nn.Parameter(torch.tensor(-1.5))

        self.global_trend = nn.Linear(history, horizon)
        self.global_cycle = nn.Linear(history, horizon)
        self.local_trend = nn.Linear(history, horizon)
        self.local_cycle = nn.Linear(history, horizon)
        self.coordinate_gate = nn.Sequential(
            nn.Linear(5, 16), nn.SiLU(), nn.Linear(16, self.future_tokens),
        )
        self.numeric_encoder = nn.Sequential(
            nn.LayerNorm(patch), nn.Linear(patch, width), nn.GELU(),
            nn.Linear(width, width), nn.LayerNorm(width),
        )
        self.numeric_dynamics = nn.GRU(width, width, batch_first=True)
        self.numeric_rollout = nn.GRU(width, width, batch_first=True)
        self.event_content_norm = nn.LayerNorm(text_dim)
        self.event_content = nn.Sequential(
            nn.Linear(text_dim, width, bias=False), nn.GELU(),
            nn.Linear(width, width, bias=False),
        )
        self.event_presence = nn.Sequential(
            nn.Linear(5, width, bias=False), nn.SiLU(),
            nn.Linear(width, width, bias=False),
        )
        self.event_fusion_norm = nn.LayerNorm(width)
        # A shared semantic-to-dynamics operator is updated analytically from
        # the observed part of each window through a differentiable ridge step.
        self.system_key = nn.Identity()
        self.system_prior = nn.Linear(width, width, bias=False)
        self.system_ridge_raw = nn.Parameter(torch.tensor(2.0))
        # With bias disabled, an unavailable/zero report yields an exactly zero
        # semantic response instead of a learned pseudo-event.
        # Each semantic impulse parameterizes a stable continuous response:
        # positive decay controls recovery, delay controls latency, and a
        # damped oscillatory pair permits overshoot and sign reversal.
        self.response_amplitude = nn.Linear(
            width, self.response_modes * width, bias=False,
        )
        self.response_rate = nn.Linear(2 * width, self.response_modes)
        self.response_frequency = nn.Linear(2 * width, self.response_modes)
        self.response_delay = nn.Linear(2 * width, self.response_modes)
        self.response_mix = nn.Linear(2 * width, self.response_modes)
        self.response_certificate = nn.Sequential(
            nn.Linear(2 * width, width), nn.SiLU(),
            nn.Linear(width, width, bias=False),
        )
        self.numeric_change_certificate = nn.Sequential(
            nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, width, bias=False),
        )
        self.event_consistency_head = nn.Sequential(
            nn.Linear(2 * width, width // 2), nn.SiLU(),
            nn.Linear(width // 2, 1),
        )
        self.control_encoder = nn.Sequential(
            nn.Linear(3 * width, width, bias=False), nn.SiLU(),
            nn.LayerNorm(width, elementwise_affine=False),
        )
        self.base_state = nn.Linear(width, width, bias=False)
        self.operator_in = nn.Linear(width, rank, bias=False)
        self.operator_gate = nn.Linear(width, rank, bias=False)
        self.operator_out = nn.Linear(rank, width, bias=False)
        self.state_norm = nn.LayerNorm(width)
        self.patch_decoder = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
            nn.Linear(width, patch),
        )

        self.apply(self._init)
        for layer in (self.global_trend, self.global_cycle,
                      self.local_trend, self.local_cycle):
            nn.init.constant_(layer.weight, 1.0 / history)
            nn.init.zeros_(layer.bias)
        nn.init.zeros_(self.coordinate_gate[-1].weight)
        nn.init.constant_(self.coordinate_gate[-1].bias, 1.0)
        nn.init.normal_(self.phase, std=.02)
        nn.init.eye_(self.system_prior.weight)
        nn.init.constant_(self.response_rate.bias, -1.5)
        nn.init.constant_(self.response_frequency.bias, -2.0)
        nn.init.constant_(self.response_delay.bias, -2.0)
        nn.init.zeros_(self.patch_decoder[-1].weight)
        nn.init.zeros_(self.patch_decoder[-1].bias)

        # Build the optional correction only after V10 is completely
        # initialized.  The forked RNG makes every original V10 parameter and
        # subsequent stochastic operation identical to the unmodified model;
        # otherwise merely inserting modules changes the claimed baseline.
        if contextual_numeric_memory:
            base_seed = torch.initial_seed()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(base_seed ^ 0x5EEDC0DE)
                numeric_layer = nn.TransformerEncoderLayer(
                    d_model=width, nhead=4, dim_feedforward=4 * width,
                    dropout=.05, activation="gelu", batch_first=True,
                    norm_first=True,
                )
                self.contextual_numeric_encoder = nn.TransformerEncoder(
                    numeric_layer, num_layers=2, norm=nn.LayerNorm(width)
                )
                self.numeric_future_query = nn.Parameter(
                    torch.empty(1, self.future_tokens, width)
                )
                self.numeric_cross_attention = nn.MultiheadAttention(
                    width, 4, dropout=.05, batch_first=True
                )
                self.contextual_numeric_decoder = nn.Sequential(
                    nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                    nn.Linear(width, patch),
                )
                self.contextual_numeric_encoder.apply(self._init)
                self.numeric_cross_attention.apply(self._init)
                self.contextual_numeric_decoder.apply(self._init)
                nn.init.normal_(self.numeric_future_query, std=.02)
                nn.init.zeros_(self.contextual_numeric_decoder[-1].weight)
                nn.init.zeros_(self.contextual_numeric_decoder[-1].bias)
        if temporal_retrieval:
            base_seed = torch.initial_seed()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(base_seed ^ 0x71AE5EED)
                self.time_encoder = nn.Sequential(
                    nn.Linear(6, width), nn.SiLU(),
                    nn.Linear(width, width), nn.LayerNorm(width),
                )
                self.retrieval_query = nn.Linear(width, width, bias=False)
                self.retrieval_key = nn.Linear(2 * width, width, bias=False)
                self.retrieval_numeric_decoder = nn.Sequential(
                    nn.LayerNorm(width), nn.Linear(width, width), nn.SiLU(),
                    nn.Linear(width, patch),
                )
                self.retrieval_numeric_scale_raw = nn.Parameter(
                    torch.tensor(0.0)
                )
                self.retrieval_semantic_scale_raw = nn.Parameter(
                    torch.tensor(-4.0)
                )
                self.time_encoder.apply(self._init)
                self.retrieval_query.apply(self._init)
                self.retrieval_key.apply(self._init)
                self.retrieval_numeric_decoder.apply(self._init)
                nn.init.zeros_(self.retrieval_numeric_decoder[-1].weight)
                nn.init.zeros_(self.retrieval_numeric_decoder[-1].bias)
        if native_destationary_base:
            native_width, native_heads = 512, 8
            base_seed = torch.initial_seed()
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(base_seed ^ 0xD357A710)
                self.native_width = native_width
                self.native_label = history // 2
                self.native_value_embedding = nn.Conv1d(
                    1, native_width, kernel_size=3, padding=1,
                    padding_mode="circular", bias=False,
                )
                nn.init.kaiming_normal_(
                    self.native_value_embedding.weight,
                    mode="fan_in", nonlinearity="leaky_relu",
                )
                position_count = max(
                    history, self.native_label + horizon
                )
                position = torch.arange(
                    position_count, dtype=torch.float32
                ).unsqueeze(1)
                divisor = torch.exp(
                    torch.arange(0, native_width, 2, dtype=torch.float32)
                    * -(torch.log(torch.tensor(10000.0)) / native_width)
                )
                positional = torch.zeros(1, position_count, native_width)
                positional[0, :, 0::2] = torch.sin(position * divisor)
                positional[0, :, 1::2] = torch.cos(position * divisor)
                self.register_buffer("native_position", positional)
                self.native_embedding_dropout = nn.Dropout(.1)
                self.native_text_embedding = nn.Sequential(
                    nn.LayerNorm(text_dim),
                    nn.Linear(text_dim, native_width, bias=False),
                )
                self.native_text_scale_raw = nn.Parameter(torch.tensor(-6.0))
                self.native_tau = _StationarityProjector(history, 1)
                self.native_delta = _StationarityProjector(history, history)
                self.native_semantic_state = nn.Sequential(
                    nn.LayerNorm(text_dim), nn.Linear(text_dim, 256), nn.GELU(),
                )
                self.native_semantic_tau = nn.Linear(256, 1, bias=False)
                self.native_semantic_delta = nn.Linear(
                    256, history, bias=False
                )
                self.native_encoder = nn.ModuleList([
                    _DestationaryEncoderBlock(
                        native_width, native_heads, .1
                    ) for _ in range(2)
                ])
                self.native_decoder = _DestationaryDecoderBlock(
                    native_width, native_heads, .1
                )
                self.native_encoder_norm = nn.LayerNorm(native_width)
                self.native_decoder_norm = nn.LayerNorm(native_width)
                self.native_output = nn.Linear(native_width, 1)
                nn.init.zeros_(self.native_semantic_tau.weight)
                nn.init.zeros_(self.native_semantic_delta.weight)
                nn.init.zeros_(self.native_output.weight)
                nn.init.zeros_(self.native_output.bias)

    @staticmethod
    def _init(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def _decompose(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.trend_kernel // 2
        trend = F.avg_pool1d(
            F.pad(x.unsqueeze(1), (p, p), mode="replicate"),
            self.trend_kernel, stride=1,
        ).squeeze(1)
        return trend, x - trend

    def _native_base(self, values: torch.Tensor, text: torch.Tensor,
                     available: torch.Tensor,
                     reliability: torch.Tensor) -> tuple[
                         torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
                     ]:
        raw = values.unsqueeze(-1)
        mean = raw.mean(1, keepdim=True).detach()
        centered = raw - mean
        std = torch.sqrt(
            centered.var(1, keepdim=True, unbiased=False) + 1e-5
        ).detach()
        normalized = centered / std

        history_text = text[:, :self.history]
        history_mask = available[:, :self.history].to(text.dtype).unsqueeze(-1)
        # Preserve V10's expressive absolute semantic representation.  The
        # marginal consistency certificate computed by the causal branch is
        # responsible for admitting or rejecting it; destructive centering
        # here would discard useful event identity on informative datasets.
        semantic_state_summary = (
            history_text * history_mask
        ).sum(1) / history_mask.sum(1).clamp_min(1.0)
        semantic_state = self.native_semantic_state(semantic_state_summary)
        certified = reliability[:, None]
        if not self.use_text:
            certified = torch.zeros_like(certified)
        semantic_tau = certified * .1 * torch.tanh(
            self.native_semantic_tau(semantic_state)
        )
        semantic_delta = certified * .1 * torch.tanh(
            self.native_semantic_delta(semantic_state)
        )
        tau_log = self.native_tau(raw.detach(), std) + semantic_tau
        tau = torch.exp(tau_log.clamp(max=4.0)).squeeze(-1)
        delta = self.native_delta(raw.detach(), mean) + semantic_delta

        text_scale = F.softplus(self.native_text_scale_raw)
        encoded_text = self.native_text_embedding(text)
        encoder = self.native_embedding_dropout(
            self.native_value_embedding(
                normalized.transpose(1, 2)
            ).transpose(1, 2)
            + self.native_position[:, :self.history]
            + text_scale * certified.unsqueeze(-1)
            * encoded_text[:, :self.history] * history_mask
        )
        for block in self.native_encoder:
            encoder = block(encoder, tau, delta)
        encoder = self.native_encoder_norm(encoder)

        decoder_values = torch.cat([
            normalized[:, -self.native_label:],
            normalized.new_zeros(
                normalized.size(0), self.horizon, 1
            ),
        ], 1)
        decoder_text = torch.cat([
            encoded_text[:, self.history - self.native_label:self.history],
            encoded_text[:, self.history:],
        ], 1)
        decoder_mask = torch.cat([
            available[:, self.history - self.native_label:self.history],
            available[:, self.history:],
        ], 1).to(text.dtype).unsqueeze(-1)
        decoder = self.native_embedding_dropout(
            self.native_value_embedding(
                decoder_values.transpose(1, 2)
            ).transpose(1, 2)
            + self.native_position[:, :self.native_label + self.horizon]
            + text_scale * certified.unsqueeze(-1)
            * decoder_text * decoder_mask
        )
        decoder = self.native_decoder(decoder, encoder, tau, delta)
        decoder = self.native_decoder_norm(decoder)
        correction = (
            self.native_output(decoder[:, -self.horizon:]) * std
        )[..., 0]
        return correction, tau.mean(), delta.square().mean().sqrt(), text_scale

    def forward(self, history: torch.Tensor, text: torch.Tensor,
                report_age: torch.Tensor | None = None,
                text_available: torch.Tensor | None = None,
                time_features: torch.Tensor | None = None,
                semantic_admission: torch.Tensor | None = None,
                semantic_history_drive: torch.Tensor | None = None,
                return_aux: bool = False):
        del report_age
        batch = history.size(0); values = history[..., 0]
        gt, gc = self._decompose(values)
        global_base = self.global_trend(gt) + self.global_cycle(gc)
        level = values.mean(1, keepdim=True)
        scale = values.std(1, keepdim=True, unbiased=False).clamp_min(1e-4)
        local = (values - level) / scale
        lt, lc = self._decompose(local)
        local_shape = self.local_trend(lt) + self.local_cycle(lc)
        stats = torch.cat([
            level, scale.log(), values[:, -1:], values[:, -1:] - values[:, :1],
            local[:, -24:].mean(1, keepdim=True),
        ], 1)
        coordinate_gate = torch.sigmoid(
            self.coordinate_gate(stats)
        ).unsqueeze(-1)
        if self.coordinate_gate_override is not None:
            coordinate_gate = torch.full_like(
                coordinate_gate, self.coordinate_gate_override
            )
        elif self.coordinate_shift_strength:
            coordinate_shift = torch.sqrt(
                level.square() + scale.log().square() + 1e-8
            ).unsqueeze(-1)
            coordinate_gate = 1.0 - (1.0 - coordinate_gate) * torch.exp(
                -self.coordinate_shift_strength * coordinate_shift
            )
        if self.ablation == "no_local_coordinate":
            coordinate_gate = torch.zeros_like(coordinate_gate)

        numeric = self.numeric_encoder(
            local.reshape(batch, self.history_tokens, self.patch)
        )
        _, numeric_state = self.numeric_dynamics(numeric)
        numeric_state = numeric_state[-1]
        token_count = self.history_tokens + self.future_tokens
        text_patches = text.reshape(batch, token_count, self.patch, text.size(-1))
        if text_available is None:
            # Infer report availability when an explicit mask is not supplied.
            available = text.abs().sum(-1).ne(0)
        else:
            available = text_available.bool()
        available_patches = available.reshape(batch, token_count, self.patch)
        weights = available_patches.to(text.dtype).unsqueeze(-1)
        event_rows = (text_patches * weights).sum(2) / weights.sum(2).clamp_min(1.0)
        token_available = available_patches.any(2)
        token_mask = token_available.unsqueeze(-1).to(text.dtype)
        content = self.event_content(self.event_content_norm(event_rows))
        mean = event_rows.mean(-1, keepdim=True)
        # torch.linalg.vector_norm has a zero subgradient at the zero vector,
        # unlike sqrt(x + eps), and therefore preserves exact absence.
        rms = torch.linalg.vector_norm(
            event_rows, dim=-1, keepdim=True
        ) / (event_rows.size(-1) ** 0.5)
        std = event_rows.std(-1, keepdim=True, unbiased=False)
        max_abs = event_rows.abs().amax(-1, keepdim=True)
        presence = self.event_presence(torch.cat([
            mean, rms, std, max_abs, token_mask,
        ], -1))
        if self.ablation == "no_semantic_content":
            content = torch.zeros_like(content)
        if self.ablation == "no_event_presence":
            presence = torch.zeros_like(presence)
        # Mask after every affine normalization: unavailable reports must remain
        # a structural zero even after training.
        events = self.event_fusion_norm(content + presence) * token_mask
        if semantic_admission is None:
            admission = text.new_ones(batch, 1, 1)
        else:
            admission = semantic_admission.reshape(batch, 1, 1).to(text.dtype)
        events = events * admission
        if not self.use_text:
            events = torch.zeros_like(events)
            token_available = torch.zeros_like(token_available)

        history_event = events[:, :self.history_tokens]
        if self.temporal_retrieval and time_features is not None:
            time_rows = time_features.reshape(
                batch, token_count, self.patch, time_features.size(-1)
            ).mean(2)
            time_state = self.time_encoder(time_rows)
            retrieval_query = self.retrieval_query(
                time_state[:, self.history_tokens:]
            )
            retrieval_key = self.retrieval_key(torch.cat([
                time_state[:, :self.history_tokens], numeric,
            ], -1))
            retrieval_weights = torch.softmax(
                torch.einsum(
                    "bfw,bhw->bfh", retrieval_query, retrieval_key
                ) / retrieval_query.size(-1) ** .5,
                dim=-1,
            )
            retrieved_numeric = torch.einsum(
                "bfh,bhw->bfw", retrieval_weights, numeric
            )
            retrieved_event = torch.einsum(
                "bfh,bhw->bfw", retrieval_weights, history_event
            )
            retrieval_numeric = self.retrieval_numeric_decoder(
                retrieved_numeric
            )
            retrieval_numeric_scale = torch.sigmoid(
                self.retrieval_numeric_scale_raw
            )
            retrieval_semantic_scale = torch.sigmoid(
                self.retrieval_semantic_scale_raw
            )
            if self.ablation == "no_temporal_retrieval":
                retrieval_numeric = torch.zeros_like(retrieval_numeric)
                retrieved_event = torch.zeros_like(retrieved_event)
        else:
            retrieval_weights = values.new_zeros(
                batch, self.future_tokens, self.history_tokens
            )
            retrieval_numeric = values.new_zeros(
                batch, self.future_tokens, self.patch
            )
            retrieved_event = values.new_zeros(
                batch, self.future_tokens, numeric.size(-1)
            )
            retrieval_numeric_scale = values.new_zeros(())
            retrieval_semantic_scale = values.new_zeros(())

        # The observed history calibrates semantic response reliability.
        history_mask = token_available[:, :self.history_tokens]
        observed_numeric_change = numeric[:, 1:] - numeric[:, :-1]
        history_numeric = numeric[:, :-1]
        zero_history_event = torch.zeros_like(history_event[:, :-1])
        semantic_history_change = (
            self.response_certificate(torch.cat([
                history_event[:, :-1], history_numeric,
            ], -1))
            - self.response_certificate(torch.cat([
                zero_history_event, history_numeric,
            ], -1))
        )
        certified_numeric_change = (
            self.numeric_change_certificate(history_numeric)
            + semantic_history_change
        )
        positive_consistency_logit = self.event_consistency_head(torch.cat([
            history_event[:, :-1], numeric[:, :-1],
        ], -1)).squeeze(-1)
        if batch > 1:
            negative_history_event = torch.roll(
                history_event[:, :-1], max(1, batch // 2), dims=0
            )
        else:
            negative_history_event = torch.roll(
                history_event[:, :-1], 1, dims=1
            )
        negative_consistency_logit = self.event_consistency_head(torch.cat([
            negative_history_event, numeric[:, :-1],
        ], -1)).squeeze(-1)
        certificate_mask = history_mask[:, :-1].to(events.dtype).unsqueeze(-1)
        calibration_difference = (
            certified_numeric_change - observed_numeric_change.detach()
        ) * certificate_mask
        certificate_count = certificate_mask.sum((1, 2)).clamp_min(1.0)
        certificate_error = calibration_difference.square().sum((1, 2)) / (
            certificate_count * observed_numeric_change.size(-1)
        )
        observed_energy = (
            (observed_numeric_change.detach().square() * certificate_mask)
            .sum((1, 2))
            / (certificate_count * observed_numeric_change.size(-1))
        ).clamp_min(1e-3)
        relative_certificate_error = certificate_error / observed_energy
        directional_agreement = (
            F.cosine_similarity(
                certified_numeric_change,
                observed_numeric_change.detach(), dim=-1, eps=1e-6,
            ) * history_mask[:, :-1].to(events.dtype)
        ).sum(1) / history_mask[:, :-1].sum(1).clamp_min(1)
        response_reliability = (
            torch.sigmoid(2.0 * directional_agreement)
            / (1.0 + relative_certificate_error)
        )
        causal_calibration_loss = (
            F.smooth_l1_loss(
                certified_numeric_change, observed_numeric_change.detach(),
                reduction="none",
            ) * certificate_mask
        ).sum() / (
            certificate_mask.sum().clamp_min(1.0)
            * observed_numeric_change.size(-1)
        )
        consistency_mask = history_mask[:, :-1].to(events.dtype)
        event_consistency_loss = (
            (
                F.softplus(-positive_consistency_logit)
                + F.softplus(negative_consistency_logit)
            ) * consistency_mask
        ).sum() / consistency_mask.sum().clamp_min(1.0)
        future_event = events[:, self.history_tokens:]
        query_mask = token_available[:, self.history_tokens:].unsqueeze(-1)
        # A global response map is adapted with paired historical observations
        # and applied to future report representations.
        identified_history_event = history_event[:, :-1]
        identified_mask = history_mask[:, :-1].to(events.dtype)
        history_key = F.normalize(
            self.system_key(identified_history_event), dim=-1, eps=1e-6
        ) * identified_mask.unsqueeze(-1)
        future_key = F.normalize(
            self.system_key(future_event), dim=-1, eps=1e-6
        ) * query_mask.to(events.dtype)
        prior_history_change = self.system_prior(identified_history_event)
        prior_future_change = self.system_prior(future_event)
        residual_change = (
            observed_numeric_change.detach() - prior_history_change
        ) * identified_mask.unsqueeze(-1)
        # One closed-form IRLS step: obtain the ridge initializer, measure only
        # its unexplained historical residual, and then solve the Cauchy-
        # weighted system.  This prevents an immature global prior from
        # labelling ordinary transitions as outliers early in training.
        ridge = F.softplus(self.system_ridge_raw) + 1e-3
        identity = torch.eye(
            history_key.size(-1), device=history_key.device,
            dtype=history_key.dtype,
        ).unsqueeze(0)
        initial_gram = torch.einsum(
            "bhr,bhs->brs", history_key, history_key
        )
        initial_operator = torch.linalg.solve(
            initial_gram + ridge * identity,
            torch.einsum(
                "bhr,bhw->brw", history_key, residual_change
            ),
        )
        initial_fit = torch.einsum(
            "bhr,brw->bhw", history_key, initial_operator
        )
        unexplained_residual = (
            residual_change - initial_fit
        ) * identified_mask.unsqueeze(-1)
        residual_norm = torch.linalg.vector_norm(
            unexplained_residual, dim=-1
        ) / unexplained_residual.size(-1) ** .5
        masked_norm = residual_norm.masked_fill(
            identified_mask.logical_not(), float("nan")
        )
        robust_scale = torch.nanmedian(masked_norm, dim=1).values.detach()
        robust_scale = torch.nan_to_num(
            robust_scale, nan=1.0, posinf=1.0, neginf=1.0
        ).clamp_min(1e-4)
        robust_weight = torch.rsqrt(
            1.0 + (residual_norm / robust_scale.unsqueeze(-1)).square()
        ) * identified_mask
        if self.ablation == "no_robust_weighting":
            robust_weight = identified_mask
        square_root_weight = (
            (robust_weight + 1e-8).sqrt() * identified_mask
        ).unsqueeze(-1)
        weighted_key = history_key * square_root_weight
        weighted_residual = residual_change * square_root_weight
        gram = torch.einsum("bhr,bhs->brs", weighted_key, weighted_key)
        posterior_operator = torch.linalg.solve(
            gram + ridge * identity,
            torch.einsum(
                "bhr,bhw->brw", weighted_key, weighted_residual
            ),
        )
        posterior_correction = torch.einsum(
            "bfr,brw->bfw", future_key, posterior_operator
        )
        if self.ablation == "no_system_identification":
            posterior_correction = torch.zeros_like(posterior_correction)
        semantic_drive = (
            (prior_future_change + posterior_correction)
            * query_mask.to(events.dtype)
            + retrieval_semantic_scale * retrieved_event
        )
        if semantic_history_drive is not None:
            if semantic_history_drive.shape != semantic_drive.shape:
                raise ValueError(
                    "semantic_history_drive must have shape "
                    f"{tuple(semantic_drive.shape)}, got "
                    f"{tuple(semantic_history_drive.shape)}"
                )
            semantic_drive = semantic_drive + semantic_history_drive
        phase = self.phase.expand(batch, -1, -1)

        if self.contextual_numeric_memory:
            numeric_memory = self.contextual_numeric_encoder(numeric)
            numeric_query = self.numeric_future_query.expand(batch, -1, -1)
            contextual_numeric, _ = self.numeric_cross_attention(
                numeric_query, numeric_memory, numeric_memory,
                need_weights=False,
            )
            contextual_numeric = self.contextual_numeric_decoder(
                contextual_numeric
            )
            if self.ablation == "no_contextual_numeric_memory":
                contextual_numeric = torch.zeros_like(contextual_numeric)
        else:
            contextual_numeric = values.new_zeros(
                batch, self.future_tokens, self.patch
            )

        local_base = level + scale * local_shape
        base = (
            coordinate_gate
            * local_base.reshape(batch, self.future_tokens, self.patch)
            + (1.0 - coordinate_gate)
            * global_base.reshape(batch, self.future_tokens, self.patch)
        )
        if self.native_destationary_base:
            native_correction, native_tau, native_delta, native_text_scale = (
                self._native_base(
                    values, text * admission, available,
                    response_reliability.detach()
                )
            )
        else:
            native_correction = values.new_zeros(batch, self.horizon)
            native_tau = values.new_zeros(())
            native_delta = values.new_zeros(())
            native_text_scale = values.new_zeros(())
        base = base + scale.unsqueeze(-1) * contextual_numeric
        base = (
            base
            + scale.unsqueeze(-1)
            * retrieval_numeric_scale * retrieval_numeric
        )
        # Stable delayed response to reports available at the forecast origin.
        h = numeric_state
        amplitudes: list[torch.Tensor] = []
        rates: list[torch.Tensor] = []
        frequencies: list[torch.Tensor] = []
        delays: list[torch.Tensor] = []
        mixes: list[torch.Tensor] = []
        responses, consistencies = [], []
        modulations, updates = [], []
        numeric_changes, semantic_changes = [], []
        for t in range(self.future_tokens):
            event_t = semantic_drive[:, t]
            context_t = torch.cat([h, event_t], -1)
            consistency_t = torch.sigmoid(
                self.event_consistency_head(torch.cat([event_t, h], -1))
            )
            if self.ablation == "no_reliability_certificate":
                consistency_t = torch.ones_like(consistency_t)
            amplitude_t = self.response_amplitude(event_t).reshape(
                batch, self.response_modes, -1
            ) * consistency_t.unsqueeze(-1)
            amplitudes.append(amplitude_t)
            rates.append(F.softplus(self.response_rate(context_t)) + .02)
            frequencies.append(
                .5 * torch.pi * torch.sigmoid(
                    self.response_frequency(context_t)
                )
            )
            delays.append(
                .5 * self.future_tokens
                * torch.sigmoid(self.response_delay(context_t))
            )
            mixes.append(torch.tanh(self.response_mix(context_t)))
            consistencies.append(consistency_t)

            event_index = torch.arange(
                t + 1, device=events.device, dtype=events.dtype
            ).view(1, t + 1, 1)
            elapsed = torch.as_tensor(
                float(t), device=events.device, dtype=events.dtype
            ).view(1, 1, 1) - event_index
            rate = torch.stack(rates, 1)
            frequency = torch.stack(frequencies, 1)
            delay = torch.stack(delays, 1)
            mix = torch.stack(mixes, 1)
            shifted = (elapsed - delay).clamp_min(0.0)
            onset = torch.sigmoid(2.0 * (elapsed - delay))
            envelope = torch.exp(-rate * shifted)
            angle = frequency * shifted
            kernel = onset * envelope * (
                torch.cos(angle) + mix * torch.sin(angle)
            )
            response_t = torch.einsum(
                "bjm,bjmw->bw", kernel, torch.stack(amplitudes, 1)
            ) / self.response_modes ** .5
            if self.ablation != "no_reliability_certificate":
                response_t = response_t * response_reliability[:, None]
            if self.ablation == "no_response_dynamics":
                response_t = event_t
            responses.append(response_t)

            if self.ablation == "no_numeric_rollout":
                state_t = h
            else:
                state_t, _state_hidden = self.numeric_rollout(
                    phase[:, t].unsqueeze(1),
                    h.unsqueeze(0),
                )
                state_t = state_t[:, 0]
            response_coordinate_t = (
                phase[:, t] * response_t.norm(dim=-1, keepdim=True)
            )
            control_t = self.control_encoder(torch.cat([
                event_t, response_t, response_coordinate_t,
            ], -1))
            modulation_t = torch.tanh(self.operator_gate(control_t))
            low_rank_t = self.operator_out(
                modulation_t * self.operator_in(state_t)
            )
            response_gate = torch.tanh(response_t.norm(dim=-1, keepdim=True))
            low_rank_t = low_rank_t * response_gate
            if self.ablation == "no_low_rank_transport":
                low_rank_t = torch.zeros_like(low_rank_t)
            numeric_t = self.state_norm(
                self.base_state(state_t) + phase[:, t]
            )
            transported_t = self.state_norm(
                self.base_state(state_t) + phase[:, t] + low_rank_t
            )
            numeric_change_t = self.patch_decoder(numeric_t)
            semantic_change_t = (
                self.patch_decoder(transported_t) - numeric_change_t
            )
            numeric_changes.append(numeric_change_t)
            semantic_changes.append(semantic_change_t)
            modulations.append(modulation_t)
            updates.append(low_rank_t)
            h = state_t

        semantic_response = torch.stack(responses, 1)
        event_consistency = torch.stack(consistencies, 1)
        modulation = torch.stack(modulations, 1)
        low_rank = torch.stack(updates, 1)
        numeric_change = torch.stack(numeric_changes, 1)
        semantic_change = torch.stack(semantic_changes, 1)
        change = numeric_change + semantic_change
        response_rate = torch.stack(rates, 1)
        response_frequency = torch.stack(frequencies, 1)
        response_delay = torch.stack(delays, 1)
        control_scale = F.softplus(self.control_scale_raw)
        autonomous_forecast = (
            base + scale.unsqueeze(-1) * control_scale * change
        ).reshape(batch, self.horizon)
        forecast = autonomous_forecast + native_correction.reshape(
            batch, self.horizon
        )
        if not return_aux:
            return forecast
        return forecast, {
            "operator_modulation": modulation.abs().mean(),
            "operator_update": low_rank.square().mean().sqrt(),
            "operator_scale": control_scale,
            "local_coordinate_weight": coordinate_gate.mean(),
            "semantic_content_energy": content.square().mean().sqrt(),
            "event_presence_energy": presence.square().mean().sqrt(),
            "semantic_response_energy": semantic_response.square().mean().sqrt(),
            "semantic_drive_energy": semantic_drive.square().mean().sqrt(),
            "system_identification_update": (
                posterior_correction.square().mean().sqrt()
            ),
            "system_identification_ridge": ridge,
            "system_robust_weight": robust_weight.mean(),
            "response_decay": response_rate.mean(),
            "response_delay": response_delay.mean(),
            "response_frequency": response_frequency.mean(),
            "response_reliability": response_reliability.mean(),
            "response_reliability_per_sample": response_reliability,
            "causal_calibration_loss": causal_calibration_loss,
            "event_consistency_loss": event_consistency_loss,
            "event_consistency": event_consistency.mean(),
            "certificate_relative_error": relative_certificate_error.mean(),
            "certificate_directional_agreement": directional_agreement.mean(),
            "semantic_forecast_effect": semantic_change.square().mean().sqrt(),
            "temporal_retrieval_concentration": (
                retrieval_weights.square().sum(-1).mean()
            ),
            "temporal_numeric_effect": (
                retrieval_numeric_scale * retrieval_numeric
            ).square().mean().sqrt(),
            "temporal_semantic_effect": (
                retrieval_semantic_scale * retrieved_event
            ).square().mean().sqrt(),
            "native_attention_tau": native_tau,
            "native_attention_delta": native_delta,
            "native_attention_text_scale": native_text_scale,
            "coordinate_forecast": base.reshape(batch, self.horizon),
            "autonomous_forecast": autonomous_forecast,
            "native_correction": native_correction.reshape(
                batch, self.horizon
            ),
        }
