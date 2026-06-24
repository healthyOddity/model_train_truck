from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from .config import CONTROL_NAMES
from .dynamics import NominalTruckDynamics, wrap_angle_error_torch


@dataclass
class PointResidualRolloutOutputs:
    state_rollout: torch.Tensor
    derivative_rollout: torch.Tensor
    force_query_rollout: torch.Tensor


@dataclass
class PointResidualDenseRolloutOutputs:
    interval_state_rollout: torch.Tensor
    dense_state_rollout: torch.Tensor
    force_query_rollout: torch.Tensor


def infer_max_row_gap_from_branch_dim(branch_input_dim: int) -> int:
    safe_dim = int(branch_input_dim)
    control_dim = len(CONTROL_NAMES)
    minimum_dim = 3 + control_dim * 2 + 1
    stride_dim = len(CONTROL_NAMES) + 1
    if safe_dim < minimum_dim or (safe_dim - (3 + control_dim)) % stride_dim != 0:
        raise ValueError(
            "Unexpected point-residual branch dimension. "
            "Expected 3 + control_dim*(gap+1) + gap features "
            f"(control_dim={control_dim}), got {safe_dim}."
        )
    return (safe_dim - (3 + control_dim)) // stride_dim


def build_point_branch_features_np(
    current_states: np.ndarray,
    interval_control_point_sequence: np.ndarray,
    substep_dt_sequence: np.ndarray,
) -> np.ndarray:
    current_states = np.asarray(current_states, dtype=np.float32)
    if current_states.ndim != 2 or current_states.shape[1] < 6:
        raise ValueError(f"Expected current_states shape [N, >=6], got {current_states.shape}")
    interval_control_point_sequence = np.asarray(interval_control_point_sequence, dtype=np.float32)
    substep_dt_sequence = np.asarray(substep_dt_sequence, dtype=np.float32)
    if interval_control_point_sequence.ndim != 3:
        raise ValueError(
            "Expected interval_control_point_sequence shape [N, control_node_count, control_dim], "
            f"got {interval_control_point_sequence.shape}"
        )
    if substep_dt_sequence.ndim != 2:
        raise ValueError(f"Expected substep_dt_sequence shape [N, substep_count], got {substep_dt_sequence.shape}")
    velocity_state = current_states[:, 3:6]
    control_features = interval_control_point_sequence.reshape(current_states.shape[0], -1)
    dt_features = substep_dt_sequence.reshape(current_states.shape[0], -1)
    return np.concatenate(
        [velocity_state, control_features, dt_features],
        axis=1,
    ).astype(np.float32)


def build_point_branch_features_torch(
    current_state: torch.Tensor,
    interval_control_point_sequence: torch.Tensor,
    substep_dt_sequence: torch.Tensor,
) -> torch.Tensor:
    if current_state.ndim != 2 or current_state.shape[1] < 6:
        raise ValueError(f"Expected current_state shape [batch, >=6], got {tuple(current_state.shape)}")
    if interval_control_point_sequence.ndim != 3:
        raise ValueError(
            "Expected interval_control_point_sequence shape [batch, control_node_count, control_dim], "
            f"got {tuple(interval_control_point_sequence.shape)}"
        )
    if substep_dt_sequence.ndim != 2:
        raise ValueError(f"Expected substep_dt_sequence shape [batch, substep_count], got {tuple(substep_dt_sequence.shape)}")
    velocity_state = current_state[:, 3:6]
    control_features = interval_control_point_sequence.reshape(current_state.shape[0], -1)
    dt_features = substep_dt_sequence.reshape(current_state.shape[0], -1)
    return torch.cat([velocity_state, control_features, dt_features], dim=1)


def build_query_time_features_np(
    dt_seq: np.ndarray,
    query_tau: np.ndarray,
) -> np.ndarray:
    dt_seq = np.asarray(dt_seq, dtype=np.float32).reshape(-1)
    query_tau = np.asarray(query_tau, dtype=np.float32).reshape(1, -1, 1)
    return (dt_seq.reshape(-1, 1, 1) * query_tau).astype(np.float32)


def build_query_time_features_torch(
    dt_values: torch.Tensor,
    query_tau: torch.Tensor,
) -> torch.Tensor:
    if dt_values.ndim != 1:
        raise ValueError(f"Expected dt_values shape [batch], got {tuple(dt_values.shape)}")
    if query_tau.ndim != 1:
        raise ValueError(f"Expected query_tau shape [query_count], got {tuple(query_tau.shape)}")
    return dt_values.view(-1, 1, 1) * query_tau.view(1, -1, 1)


def build_interval_query_time_features_np(
    substep_dt_values: np.ndarray,
    query_tau: np.ndarray,
) -> np.ndarray:
    substep_dt_values = np.asarray(substep_dt_values, dtype=np.float32).reshape(-1)
    if substep_dt_values.size == 0:
        return np.zeros((0, query_tau.shape[0], 1), dtype=np.float32)

    start_offsets = np.zeros_like(substep_dt_values)
    if substep_dt_values.size > 1:
        start_offsets[1:] = np.cumsum(substep_dt_values[:-1], dtype=np.float32)
    return (
        start_offsets.reshape(-1, 1, 1)
        + substep_dt_values.reshape(-1, 1, 1) * np.asarray(query_tau, dtype=np.float32).reshape(1, -1, 1)
    ).astype(np.float32)


def build_interval_query_time_features_torch(
    interval_offset_s: torch.Tensor,
    substep_dt_values: torch.Tensor,
    query_tau: torch.Tensor,
) -> torch.Tensor:
    return interval_offset_s.view(-1, 1, 1) + build_query_time_features_torch(substep_dt_values, query_tau)


def build_minimal_interval_control_point_sequence_torch(
    control_curr: torch.Tensor,
    control_next: torch.Tensor,
    max_row_gap: int,
) -> torch.Tensor:
    safe_gap = max(int(max_row_gap), 1)
    control_points = control_next.unsqueeze(1).repeat(1, safe_gap + 1, 1)
    control_points[:, 0] = control_curr
    control_points[:, 1] = control_next
    return control_points


def build_minimal_substep_dt_sequence_torch(
    dt_values: torch.Tensor,
    max_row_gap: int,
) -> torch.Tensor:
    safe_gap = max(int(max_row_gap), 1)
    dense_dt = torch.zeros((dt_values.shape[0], safe_gap), dtype=dt_values.dtype, device=dt_values.device)
    dense_dt[:, 0] = dt_values
    return dense_dt


def interpolate_controls_torch(
    control_curr: torch.Tensor,
    control_next: torch.Tensor,
    query_time_s: torch.Tensor,
    dt_values: torch.Tensor,
) -> torch.Tensor:
    safe_dt = torch.clamp(dt_values.view(-1, 1), min=1.0e-6)
    normalized_time = torch.clamp(query_time_s / safe_dt, min=0.0, max=1.0)
    control_delta = (control_next - control_curr).unsqueeze(1)
    return control_curr.unsqueeze(1) + normalized_time.unsqueeze(-1) * control_delta


def np_context_to_torch(context: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "feature_mean": torch.as_tensor(context["feature_mean"], dtype=torch.float32, device=device),
        "feature_scale": torch.as_tensor(context["feature_scale"], dtype=torch.float32, device=device),
    }


def normalize_branch_features_torch(
    raw_branch_features: torch.Tensor,
    branch_context: dict[str, torch.Tensor],
) -> torch.Tensor:
    return (raw_branch_features - branch_context["feature_mean"].view(1, -1)) / branch_context["feature_scale"].view(1, -1)


def normalize_trunk_features_torch(
    raw_trunk_features: torch.Tensor,
    trunk_context: dict[str, torch.Tensor],
) -> torch.Tensor:
    return (raw_trunk_features - trunk_context["feature_mean"].view(1, 1, -1)) / trunk_context["feature_scale"].view(1, 1, -1)


def _rk4_interval_step(
    dynamics: NominalTruckDynamics,
    current_state: torch.Tensor,
    control_queries: torch.Tensor,
    force_queries: torch.Tensor,
    dt_values: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    if control_queries.shape[1] != 4 or force_queries.shape[1] != 4:
        raise ValueError(
            "The 4-stage interval integrator expects exactly 4 query points "
            f"(got controls={control_queries.shape[1]}, forces={force_queries.shape[1]})."
        )

    dt_step = dt_values.view(-1, 1)
    k1, _ = dynamics.derivatives(current_state, control_queries[:, 0], force_queries[:, 0])
    # Match the query times [0, dt/3, 2dt/3, dt] with the classical RK4 3/8-rule stages.
    k2, _ = dynamics.derivatives(current_state + (dt_step / 3.0) * k1, control_queries[:, 1], force_queries[:, 1])
    k3, _ = dynamics.derivatives(
        current_state + dt_step * ((-1.0 / 3.0) * k1 + k2),
        control_queries[:, 2],
        force_queries[:, 2],
    )
    k4, _ = dynamics.derivatives(
        current_state + dt_step * (k1 - k2 + k3),
        control_queries[:, 3],
        force_queries[:, 3],
    )
    next_state = current_state + dt_step * (k1 + 3.0 * k2 + 3.0 * k3 + k4) / 8.0
    next_state = next_state.clone()
    next_state[:, 2] = wrap_angle_error_torch(next_state[:, 2])
    return next_state, k1


def rollout_interpolated_nominal_control(
    dynamics: NominalTruckDynamics,
    initial_state: torch.Tensor,
    control_sequence: torch.Tensor,
    control_next_sequence: torch.Tensor,
    dt_sequence: torch.Tensor,
    query_tau: torch.Tensor,
    transition_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_size, transition_count, control_dim = control_sequence.shape
    if control_dim != len(CONTROL_NAMES):
        raise ValueError(f"Expected control dim {len(CONTROL_NAMES)}, got {control_dim}")

    state_steps: list[torch.Tensor] = [initial_state]
    derivative_steps: list[torch.Tensor] = []

    for step_index in range(transition_count):
        current_state = state_steps[-1]
        control_curr = control_sequence[:, step_index]
        control_next = control_next_sequence[:, step_index]
        dt_values = dt_sequence[:, step_index]
        query_time_s = build_query_time_features_torch(dt_values, query_tau).squeeze(-1)
        control_queries = interpolate_controls_torch(control_curr, control_next, query_time_s, dt_values)
        force_queries = torch.zeros(
            (batch_size, query_tau.shape[0], 3),
            dtype=current_state.dtype,
            device=current_state.device,
        )

        next_state, derivatives = _rk4_interval_step(
            dynamics,
            current_state,
            control_queries,
            force_queries,
            dt_values,
        )

        if transition_mask is not None:
            valid = transition_mask[:, step_index : step_index + 1].to(dtype=next_state.dtype)
            next_state = valid * next_state + (1.0 - valid) * current_state
            derivatives = valid * derivatives

        state_steps.append(next_state)
        derivative_steps.append(derivatives)

    return torch.stack(state_steps, dim=1), torch.stack(derivative_steps, dim=1)


def rollout_point_residual_operator(
    dynamics: NominalTruckDynamics,
    model: torch.nn.Module,
    initial_state: torch.Tensor,
    control_sequence: torch.Tensor,
    control_next_sequence: torch.Tensor,
    dt_sequence: torch.Tensor,
    branch_context: dict[str, torch.Tensor],
    trunk_context: dict[str, torch.Tensor],
    query_tau: torch.Tensor,
    transition_mask: torch.Tensor | None = None,
) -> PointResidualRolloutOutputs:
    batch_size, transition_count, control_dim = control_sequence.shape
    if control_dim != len(CONTROL_NAMES):
        raise ValueError(f"Expected control dim {len(CONTROL_NAMES)}, got {control_dim}")
    max_row_gap = infer_max_row_gap_from_branch_dim(branch_context["feature_mean"].shape[0])

    state_steps: list[torch.Tensor] = [initial_state]
    derivative_steps: list[torch.Tensor] = []
    force_steps: list[torch.Tensor] = []

    for step_index in range(transition_count):
        current_state = state_steps[-1]
        control_curr = control_sequence[:, step_index]
        control_next = control_next_sequence[:, step_index]
        dt_values = dt_sequence[:, step_index]

        interval_control_points = build_minimal_interval_control_point_sequence_torch(control_curr, control_next, max_row_gap)
        substep_dt_sequence = build_minimal_substep_dt_sequence_torch(dt_values, max_row_gap)
        branch_raw = build_point_branch_features_torch(current_state, interval_control_points, substep_dt_sequence)
        trunk_raw = build_query_time_features_torch(dt_values, query_tau)
        branch_input = normalize_branch_features_torch(branch_raw, branch_context)
        trunk_input = normalize_trunk_features_torch(trunk_raw, trunk_context)

        force_queries = model(branch_input, trunk_input)
        control_queries = interpolate_controls_torch(control_curr, control_next, trunk_raw.squeeze(-1), dt_values)
        next_state, derivatives = _rk4_interval_step(
            dynamics,
            current_state,
            control_queries,
            force_queries,
            dt_values,
        )

        if transition_mask is not None:
            valid = transition_mask[:, step_index : step_index + 1].to(dtype=next_state.dtype)
            next_state = valid * next_state + (1.0 - valid) * current_state
            derivatives = valid * derivatives
            force_queries = force_queries * valid.unsqueeze(-1)

        state_steps.append(next_state)
        derivative_steps.append(derivatives)
        force_steps.append(force_queries)

    return PointResidualRolloutOutputs(
        state_rollout=torch.stack(state_steps, dim=1),
        derivative_rollout=torch.stack(derivative_steps, dim=1),
        force_query_rollout=torch.stack(force_steps, dim=1),
    )


def rollout_point_residual_operator_dense_supervision(
    dynamics: NominalTruckDynamics,
    model: torch.nn.Module,
    initial_state: torch.Tensor,
    interval_control_point_sequence: torch.Tensor,
    dense_dt_sequence: torch.Tensor,
    dense_state_mask: torch.Tensor,
    branch_context: dict[str, torch.Tensor],
    trunk_context: dict[str, torch.Tensor],
    query_tau: torch.Tensor,
) -> PointResidualDenseRolloutOutputs:
    if interval_control_point_sequence.ndim != 4:
        raise ValueError(
            "Expected interval_control_point_sequence shape [batch, transition_count, control_node_count, control_dim], "
            f"got {tuple(interval_control_point_sequence.shape)}"
        )
    batch_size, transition_count, control_node_count, control_dim = interval_control_point_sequence.shape
    if control_dim != len(CONTROL_NAMES):
        raise ValueError(f"Expected control dim {len(CONTROL_NAMES)}, got {control_dim}")
    if dense_dt_sequence.ndim != 3 or dense_state_mask.ndim != 3:
        raise ValueError(
            "Expected dense interval tensors with shape [batch, transition_count, substep_count], "
            f"got dense_dt_sequence={tuple(dense_dt_sequence.shape)}, dense_state_mask={tuple(dense_state_mask.shape)}"
        )

    substep_count = int(dense_dt_sequence.shape[2])
    if control_node_count != substep_count + 1:
        raise ValueError(
            "Expected one more control node than substeps inside every coarse interval. "
            f"Got control_node_count={control_node_count}, substep_count={substep_count}."
        )
    interval_state_steps: list[torch.Tensor] = [initial_state]
    dense_state_steps: list[torch.Tensor] = []
    force_steps: list[torch.Tensor] = []

    for step_index in range(transition_count):
        interval_start_state = interval_state_steps[-1]
        interval_control_points = interval_control_point_sequence[:, step_index]
        interval_substep_dt = dense_dt_sequence[:, step_index]

        # The operator sees one coarse interval (i -> j), while the loss supervises
        # the original sample points inside that interval via dense substeps.
        branch_raw = build_point_branch_features_torch(interval_start_state, interval_control_points, interval_substep_dt)
        branch_input = normalize_branch_features_torch(branch_raw, branch_context)

        current_state = interval_start_state
        elapsed_time = torch.zeros_like(interval_substep_dt[:, 0])
        substep_states: list[torch.Tensor] = []
        substep_forces: list[torch.Tensor] = []

        for substep_index in range(substep_count):
            substep_dt = interval_substep_dt[:, substep_index]
            valid = dense_state_mask[:, step_index, substep_index : substep_index + 1].to(dtype=current_state.dtype)
            substep_control_curr = interval_control_points[:, substep_index]
            substep_control_next = interval_control_points[:, substep_index + 1]

            trunk_raw = build_interval_query_time_features_torch(elapsed_time, substep_dt, query_tau)
            trunk_input = normalize_trunk_features_torch(trunk_raw, trunk_context)
            force_queries = model(branch_input, trunk_input)
            local_query_time = build_query_time_features_torch(substep_dt, query_tau).squeeze(-1)
            control_queries = interpolate_controls_torch(
                substep_control_curr,
                substep_control_next,
                local_query_time,
                substep_dt,
            )
            next_state, _ = _rk4_interval_step(
                dynamics,
                current_state,
                control_queries,
                force_queries,
                substep_dt,
            )

            next_state = valid * next_state + (1.0 - valid) * current_state
            force_queries = force_queries * valid.unsqueeze(-1)

            substep_states.append(next_state)
            substep_forces.append(force_queries)

            current_state = next_state
            elapsed_time = elapsed_time + valid.squeeze(-1) * substep_dt

        interval_state_steps.append(current_state)
        dense_state_steps.append(torch.stack(substep_states, dim=1))
        force_steps.append(torch.stack(substep_forces, dim=1))

    return PointResidualDenseRolloutOutputs(
        interval_state_rollout=torch.stack(interval_state_steps, dim=1),
        dense_state_rollout=torch.stack(dense_state_steps, dim=1),
        force_query_rollout=torch.stack(force_steps, dim=1),
    )


__all__ = [
    "PointResidualDenseRolloutOutputs",
    "PointResidualRolloutOutputs",
    "build_minimal_interval_control_point_sequence_torch",
    "build_minimal_substep_dt_sequence_torch",
    "build_interval_query_time_features_np",
    "build_interval_query_time_features_torch",
    "build_point_branch_features_np",
    "build_point_branch_features_torch",
    "build_query_time_features_np",
    "build_query_time_features_torch",
    "infer_max_row_gap_from_branch_dim",
    "interpolate_controls_torch",
    "normalize_branch_features_torch",
    "normalize_trunk_features_torch",
    "np_context_to_torch",
    "rollout_interpolated_nominal_control",
    "rollout_point_residual_operator",
    "rollout_point_residual_operator_dense_supervision",
]
