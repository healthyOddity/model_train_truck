from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn


def build_mlp(input_dim: int, hidden_dims: list[int], output_dim: int, dropout: float) -> nn.Sequential:
    layers: list[nn.Module] = []
    last_dim = int(input_dim)
    safe_dropout = float(np.clip(dropout, 0.0, 0.5))
    for hidden_dim in hidden_dims:
        layers.append(nn.Linear(last_dim, int(hidden_dim)))
        layers.append(nn.GELU())
        if safe_dropout > 0.0:
            layers.append(nn.Dropout(safe_dropout))
        last_dim = int(hidden_dim)
    layers.append(nn.Linear(last_dim, int(output_dim)))
    return nn.Sequential(*layers)


class PointResidualOperator(nn.Module):
    """Pointwise residual operator with interval branch features and time-query trunk."""

    def __init__(
        self,
        *,
        branch_input_dim: int,
        trunk_input_dim: int,
        latent_dim: int,
        branch_hidden_dims: list[int],
        trunk_hidden_dims: list[int],
        force_scale: list[float],
        dropout: float,
    ) -> None:
        super().__init__()
        self.branch_input_dim = int(branch_input_dim)
        self.trunk_input_dim = int(trunk_input_dim)
        self.latent_dim = int(latent_dim)
        self.output_dim = len(force_scale)

        self.branch_net = build_mlp(
            self.branch_input_dim,
            branch_hidden_dims,
            self.output_dim * self.latent_dim,
            dropout,
        )
        self.trunk_net = build_mlp(
            self.trunk_input_dim,
            trunk_hidden_dims,
            self.output_dim * self.latent_dim,
            dropout,
        )
        self.register_buffer("force_scale", torch.as_tensor(force_scale, dtype=torch.float32).view(1, 1, -1))

    def forward(self, branch_inputs: torch.Tensor, trunk_inputs: torch.Tensor) -> torch.Tensor:
        if branch_inputs.ndim != 2 or branch_inputs.shape[1] != self.branch_input_dim:
            raise ValueError(
                "Unexpected branch input shape. "
                f"Expected [batch, {self.branch_input_dim}], got {tuple(branch_inputs.shape)}"
            )
        if trunk_inputs.ndim != 3 or trunk_inputs.shape[2] != self.trunk_input_dim:
            raise ValueError(
                "Unexpected trunk input shape. "
                f"Expected [batch, query_count, {self.trunk_input_dim}], got {tuple(trunk_inputs.shape)}"
            )

        batch_size = int(branch_inputs.shape[0])
        query_count = int(trunk_inputs.shape[1])

        branch_code = self.branch_net(branch_inputs)
        branch_code = branch_code.view(batch_size, self.output_dim, self.latent_dim)

        trunk_code = self.trunk_net(trunk_inputs.reshape(batch_size * query_count, self.trunk_input_dim))
        trunk_code = trunk_code.view(batch_size, query_count, self.output_dim, self.latent_dim)

        raw_output = torch.sum(branch_code.unsqueeze(1) * trunk_code, dim=-1)
        return self.force_scale * torch.tanh(raw_output)


__all__ = ["PointResidualOperator", "build_mlp"]
