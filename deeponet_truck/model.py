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
        layers.append(nn.LeakyReLU(negative_slope=0.02))
        # layers.append(nn.Tanh())
        if safe_dropout > 0.0:
            layers.append(nn.Dropout(safe_dropout))
        last_dim = int(hidden_dim)
    layers.append(nn.Linear(last_dim, int(output_dim)))
    return nn.Sequential(*layers)


class PhysicsInformedDeepONet(nn.Module):
    """DeepONet that maps history/current-control branch and time query to residual force."""

    def __init__(
        self,
        *,
        branch_window_size: int,
        branch_input_dim: int,
        trunk_input_dim: int,
        latent_dim: int,
        branch_hidden_dims: list[int],
        trunk_hidden_dims: list[int],
        force_scale: list[float],
        dropout: float,
    ) -> None:
        super().__init__()
        self.branch_window_size = int(branch_window_size)
        self.branch_input_dim = int(branch_input_dim)
        self.trunk_input_dim = int(trunk_input_dim)
        self.latent_dim = int(latent_dim)
        self.output_dim = len(force_scale)

        self.branch_net = build_mlp(
            self.branch_window_size * self.branch_input_dim,
            branch_hidden_dims,
            self.latent_dim,
            dropout,
        )
        self.trunk_net = build_mlp(
            self.trunk_input_dim,
            trunk_hidden_dims,
            self.latent_dim,
            dropout,
        )
        self.force_heads = nn.ModuleDict(
            {
                "fx": nn.Linear(self.latent_dim, 1),
                "fy": nn.Linear(self.latent_dim, 1),
                "mz": nn.Linear(self.latent_dim, 1),
            }
        )
        for head in self.force_heads.values():
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.register_buffer("force_scale", torch.as_tensor(force_scale, dtype=torch.float32).view(1, 1, -1))

    def forward(self, branch_inputs: torch.Tensor, trunk_inputs: torch.Tensor) -> torch.Tensor:
        if branch_inputs.ndim != 3 or branch_inputs.shape[1] != self.branch_window_size or branch_inputs.shape[2] != self.branch_input_dim:
            raise ValueError(
                "Unexpected branch input shape. "
                f"Expected [batch, {self.branch_window_size}, {self.branch_input_dim}], got {tuple(branch_inputs.shape)}"
            )
        batch_size = int(branch_inputs.shape[0])
        if trunk_inputs.ndim != 3 or trunk_inputs.shape[2] != self.trunk_input_dim:
            raise ValueError(
                "Unexpected trunk input shape. "
                f"Expected [batch, query_count, {self.trunk_input_dim}], got {tuple(trunk_inputs.shape)}"
            )
        query_count = int(trunk_inputs.shape[1])

        branch_code = self.branch_net(branch_inputs.reshape(batch_size, -1))

        trunk_code = self.trunk_net(trunk_inputs.reshape(batch_size * query_count, -1))
        trunk_code = trunk_code.view(batch_size, query_count, self.latent_dim)

        shared_code = branch_code.unsqueeze(1) * trunk_code
        raw_output = torch.cat(
            [
                self.force_heads["fx"](shared_code),
                self.force_heads["fy"](shared_code),
                self.force_heads["mz"](shared_code),
            ],
            dim=-1,
        )
        return self.force_scale * torch.tanh(raw_output)
