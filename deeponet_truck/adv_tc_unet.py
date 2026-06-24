from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import BRANCH_FEATURE_NAMES, BRANCH_FRAME_COUNT, FORCE_RESIDUAL_NAMES, TRUCK_PARAMS


def build_force_scale(force_scale_factors: list[float]) -> list[float]:
    if len(force_scale_factors) != len(FORCE_RESIDUAL_NAMES):
        raise ValueError(f"Expected three force_scale_factors, got {force_scale_factors}")
    wheel_base = float(TRUCK_PARAMS["L_t"])
    return [
        float(force_scale_factors[0]) * float(TRUCK_PARAMS["m_t"]) * 9.81,
        float(force_scale_factors[1]) * float(TRUCK_PARAMS["m_t"]) * 9.81,
        float(force_scale_factors[2]) * float(TRUCK_PARAMS["m_t"]) * 9.81 * wheel_base,
    ]


def _norm_group_count(channel_count: int) -> int:
    for group_count in (8, 4, 2):
        if channel_count % group_count == 0:
            return group_count
    return 1


class TemporalConvBlock(nn.Module):
    def __init__(
        self,
        input_channels: int,
        output_channels: int,
        *,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.02,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")
        padding = dilation * (kernel_size - 1) // 2
        safe_dropout = float(np.clip(dropout, 0.0, 0.5))
        self.layers = nn.Sequential(
            nn.Conv1d(input_channels, output_channels, kernel_size, padding=padding, dilation=dilation),
            nn.GroupNorm(_norm_group_count(output_channels), output_channels),
            nn.GELU(),
            nn.Dropout(safe_dropout),
            nn.Conv1d(output_channels, output_channels, kernel_size, padding=padding, dilation=dilation),
            nn.GroupNorm(_norm_group_count(output_channels), output_channels),
            nn.GELU(),
        )
        self.residual = nn.Identity() if input_channels == output_channels else nn.Conv1d(input_channels, output_channels, 1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.layers(inputs) + self.residual(inputs)


class TemporalUNetBackbone(nn.Module):
    def __init__(
        self,
        input_channels: int,
        *,
        base_channels: int = 64,
        levels: int = 3,
        kernel_size: int = 5,
        dropout: float = 0.02,
    ) -> None:
        super().__init__()
        if levels < 2:
            raise ValueError(f"levels must be >= 2, got {levels}")
        self.input_channels = int(input_channels)
        self.base_channels = int(base_channels)
        self.levels = int(levels)
        self.kernel_size = int(kernel_size)
        self.dropout = float(dropout)

        encoder_channels = [self.base_channels * (2**level) for level in range(self.levels)]
        self.encoder_blocks = nn.ModuleList()
        previous_channels = self.input_channels
        for channel_count in encoder_channels:
            self.encoder_blocks.append(
                TemporalConvBlock(
                    previous_channels,
                    channel_count,
                    kernel_size=self.kernel_size,
                    dropout=self.dropout,
                )
            )
            previous_channels = channel_count
        self.bottleneck = TemporalConvBlock(
            encoder_channels[-1],
            encoder_channels[-1],
            kernel_size=self.kernel_size,
            dilation=2,
            dropout=self.dropout,
        )
        self.decoder_blocks = nn.ModuleList()
        current_channels = encoder_channels[-1]
        for skip_channels in reversed(encoder_channels[:-1]):
            self.decoder_blocks.append(
                TemporalConvBlock(
                    current_channels + skip_channels,
                    skip_channels,
                    kernel_size=self.kernel_size,
                    dropout=self.dropout,
                )
            )
            current_channels = skip_channels
        self.output_channels = encoder_channels[0]

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs.transpose(1, 2)
        skips: list[torch.Tensor] = []
        for index, block in enumerate(self.encoder_blocks):
            x = block(x)
            skips.append(x)
            if index < len(self.encoder_blocks) - 1:
                x = F.avg_pool1d(x, kernel_size=2, stride=2, ceil_mode=True)
        x = self.bottleneck(x)
        for skip, block in zip(reversed(skips[:-1]), self.decoder_blocks, strict=True):
            x = F.interpolate(x, size=skip.shape[-1], mode="linear", align_corners=False)
            x = block(torch.cat([x, skip], dim=1))
        return x.transpose(1, 2)


class AdvTCUNetForceOperator(nn.Module):
    """Time-conditioned temporal U-Net operator that predicts residual force queries."""

    def __init__(
        self,
        *,
        branch_input_dim: int,
        trunk_input_dim: int,
        force_scale: list[float],
        base_channels: int = 64,
        levels: int = 3,
        kernel_size: int = 5,
        query_hidden_dim: int = 96,
        dropout: float = 0.02,
    ) -> None:
        super().__init__()
        self.branch_window_size = BRANCH_FRAME_COUNT
        self.branch_input_dim = int(branch_input_dim)
        self.trunk_input_dim = int(trunk_input_dim)
        self.base_channels = int(base_channels)
        self.levels = int(levels)
        self.kernel_size = int(kernel_size)
        self.query_hidden_dim = int(query_hidden_dim)
        self.dropout = float(dropout)
        self.output_dim = len(force_scale)
        if self.branch_input_dim != len(BRANCH_FEATURE_NAMES):
            raise ValueError(f"Expected branch_input_dim={len(BRANCH_FEATURE_NAMES)}, got {self.branch_input_dim}")

        # Branch inputs are normalized physical features; the three extra
        # channels are fixed frame position, sin(position), and cos(position).
        self.unet = TemporalUNetBackbone(
            self.branch_input_dim + 3,
            base_channels=self.base_channels,
            levels=self.levels,
            kernel_size=self.kernel_size,
            dropout=self.dropout,
        )
        context_dim = 2 * self.unet.output_channels
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, self.query_hidden_dim),
            nn.GELU(),
            nn.Dropout(float(np.clip(dropout, 0.0, 0.5))),
        )
        self.query_net = nn.Sequential(
            nn.Linear(self.trunk_input_dim + 2, self.query_hidden_dim),
            nn.GELU(),
            nn.Dropout(float(np.clip(dropout, 0.0, 0.5))),
            nn.Linear(self.query_hidden_dim, self.query_hidden_dim),
            nn.GELU(),
        )
        self.force_head = nn.Linear(self.query_hidden_dim, self.output_dim)
        nn.init.zeros_(self.force_head.weight)
        nn.init.zeros_(self.force_head.bias)
        self.register_buffer("force_scale", torch.as_tensor(force_scale, dtype=torch.float32).view(1, 1, -1))

    def _branch_position_features(self, branch_inputs: torch.Tensor) -> torch.Tensor:
        batch_size, step_count, _ = branch_inputs.shape
        position = torch.linspace(
            -1.0,
            1.0,
            step_count,
            dtype=branch_inputs.dtype,
            device=branch_inputs.device,
        ).view(1, step_count, 1)
        position = position.expand(batch_size, -1, -1)
        return torch.cat([position, torch.sin(math.pi * position), torch.cos(math.pi * position)], dim=-1)

    def _query_position_features(self, trunk_inputs: torch.Tensor) -> torch.Tensor:
        batch_size, query_count, _ = trunk_inputs.shape
        position = torch.linspace(
            0.0,
            1.0,
            query_count,
            dtype=trunk_inputs.dtype,
            device=trunk_inputs.device,
        ).view(1, query_count, 1)
        position = position.expand(batch_size, -1, -1)
        return torch.cat([torch.sin(math.pi * position), torch.cos(math.pi * position)], dim=-1)

    def forward(self, branch_inputs: torch.Tensor, trunk_inputs: torch.Tensor) -> torch.Tensor:
        if branch_inputs.ndim != 3:
            raise ValueError(f"Expected branch_inputs [batch, time, channel], got {tuple(branch_inputs.shape)}")
        if trunk_inputs.ndim != 3:
            raise ValueError(f"Expected trunk_inputs [batch, query, channel], got {tuple(trunk_inputs.shape)}")
        if branch_inputs.shape[1] != self.branch_window_size or branch_inputs.shape[2] != self.branch_input_dim:
            raise ValueError(
                f"Expected branch shape [batch, {self.branch_window_size}, {self.branch_input_dim}], "
                f"got {tuple(branch_inputs.shape)}"
            )
        if trunk_inputs.shape[2] != self.trunk_input_dim:
            raise ValueError(f"Expected trunk_input_dim={self.trunk_input_dim}, got {trunk_inputs.shape[2]}")

        branch_tokens = torch.cat([branch_inputs, self._branch_position_features(branch_inputs)], dim=-1)
        branch_features = self.unet(branch_tokens)
        pooled_mean = torch.mean(branch_features, dim=1)
        pooled_max = torch.amax(branch_features, dim=1)
        context = self.context_proj(torch.cat([pooled_mean, pooled_max], dim=-1)).unsqueeze(1)

        query_tokens = torch.cat([trunk_inputs, self._query_position_features(trunk_inputs)], dim=-1)
        query_code = self.query_net(query_tokens)
        raw_force = self.force_head(torch.tanh(query_code + context))
        return self.force_scale * torch.tanh(raw_force)


class MotionSequenceDiscriminator(nn.Module):
    """Conditional discriminator for short vx/vy/r trajectories."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_channels: int = 64,
        levels: int = 3,
        kernel_size: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd.")
        layers: list[nn.Module] = []
        previous_channels = int(input_dim)
        for level in range(int(levels)):
            channels = int(hidden_channels) * (2**level)
            stride = 1 if level == 0 else 2
            layers.extend(
                [
                    nn.utils.spectral_norm(
                        nn.Conv1d(
                            previous_channels,
                            channels,
                            kernel_size=kernel_size,
                            stride=stride,
                            padding=(kernel_size - 1) // 2,
                        )
                    ),
                    nn.LeakyReLU(negative_slope=0.2, inplace=True),
                    nn.Dropout(float(np.clip(dropout, 0.0, 0.5))),
                ]
            )
            previous_channels = channels
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(
            nn.Linear(previous_channels * 2, previous_channels),
            nn.LeakyReLU(negative_slope=0.2, inplace=True),
            nn.Linear(previous_channels, 1),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        if inputs.ndim != 3:
            raise ValueError(f"Expected discriminator inputs [batch, time, channel], got {tuple(inputs.shape)}")
        features = self.conv(inputs.transpose(1, 2))
        pooled = torch.cat([torch.mean(features, dim=-1), torch.amax(features, dim=-1)], dim=-1)
        return self.head(pooled).squeeze(-1)
