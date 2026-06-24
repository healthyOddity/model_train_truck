from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from .config import (
    BRANCH_FRAME_COUNT,
    BRANCH_FEATURE_NAMES,
    CONTROL_NAMES,
    DEFAULT_MODEL_CONFIG,
    DEFAULT_TRAIN_CONFIG,
    DENSE_STATE_TIME_FRACTIONS,
    FIXED_TIME_STEP_S,
    FORCE_QUERY_TIME_FRACTIONS,
    FORCE_RESIDUAL_NAMES,
    HISTORY_FRAME_COUNT,
    MAX_FORCE_QUERY_TIME_S,
    RK_STAGE_TIME_FRACTIONS,
    STATE_LABELS,
    STATE_LOSS_WEIGHTS,
    STATE_NAMES,
    TRUNK_FEATURE_NAMES,
    TRUCK_PARAMS,
)
from .data import SegmentData
from .dynamics import NominalTruckDynamics, wrap_angle_error_np, wrap_angle_error_torch
from .model import PhysicsInformedDeepONet


CONDITION_NAMES = ("lanechange", "standstill", "stop_and_start", "straight", "turn", "unknown")
CONDITION_TO_ID = {name: index for index, name in enumerate(CONDITION_NAMES)}


@dataclass
class WindowDatasetArrays:
    branch_raw: np.ndarray
    trunk_raw: np.ndarray
    initial_state: np.ndarray
    control_seq: np.ndarray
    dt_seq: np.ndarray
    true_rollout: np.ndarray
    dense_true_state: np.ndarray
    nominal_rollout: np.ndarray
    state_mask: np.ndarray
    dense_state_mask: np.ndarray
    transition_mask: np.ndarray
    nominal_error: np.ndarray
    true_derivative: np.ndarray


def normalize_condition_name(condition: str | None) -> str:
    value = "unknown" if condition is None else str(condition).strip().lower()
    return value if value in CONDITION_TO_ID else "unknown"


def clone_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


@torch.no_grad()
def compute_nominal_rollout(
    dynamics: NominalTruckDynamics,
    initial_state: np.ndarray,
    control_sequence: np.ndarray,
    dt_values: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    initial_tensor = torch.as_tensor(initial_state.reshape(1, -1), dtype=torch.float32, device=device)
    control_tensor = torch.as_tensor(control_sequence.reshape(1, -1, len(CONTROL_NAMES)), dtype=torch.float32, device=device)
    dt_tensor = torch.as_tensor(dt_values.reshape(1, -1), dtype=torch.float32, device=device)
    mask_tensor = torch.ones((1, control_sequence.shape[0]), dtype=torch.bool, device=device)
    rollout, _ = dynamics.rollout(initial_tensor, control_tensor, dt_tensor, transition_mask=mask_tensor)
    return rollout[0].detach().cpu().numpy().astype(np.float32)


def build_window_starts(total_transitions: int, window_size: int, stride: int) -> list[int]:
    if window_size != HISTORY_FRAME_COUNT + 2:
        raise ValueError(
            f"This history-force DeepONet expects window_size={HISTORY_FRAME_COUNT + 2} "
            f"(9 history frames + current frame + next frame), got {window_size}."
        )
    if int(stride) != 1:
        raise ValueError(f"This history-force DeepONet expects window_stride=1, got {stride}.")
    if total_transitions < HISTORY_FRAME_COUNT + 1:
        return []
    last_start = total_transitions - HISTORY_FRAME_COUNT - 1
    return list(range(0, last_start + 1))


def build_branch_window_features(
    history_states: np.ndarray,
    history_controls: np.ndarray,
    current_state: np.ndarray,
    current_control: np.ndarray,
) -> np.ndarray:
    if history_states.shape != (HISTORY_FRAME_COUNT, len(STATE_NAMES)):
        raise ValueError(f"Expected history_states shape {(HISTORY_FRAME_COUNT, len(STATE_NAMES))}, got {history_states.shape}")
    if history_controls.shape != (HISTORY_FRAME_COUNT, len(CONTROL_NAMES)):
        raise ValueError(
            f"Expected history_controls shape {(HISTORY_FRAME_COUNT, len(CONTROL_NAMES))}, got {history_controls.shape}"
        )
    if current_state.shape != (len(STATE_NAMES),):
        raise ValueError(f"Expected current_state shape {(len(STATE_NAMES),)}, got {current_state.shape}")
    if current_control.shape != (len(CONTROL_NAMES),):
        raise ValueError(f"Expected current_control shape {(len(CONTROL_NAMES),)}, got {current_control.shape}")

    features = np.zeros((BRANCH_FRAME_COUNT, len(BRANCH_FEATURE_NAMES)), dtype=np.float32)
    features[:HISTORY_FRAME_COUNT, 0] = history_controls[:, 3] + history_controls[:, 4]
    features[:HISTORY_FRAME_COUNT, 1] = history_controls[:, 0] / float(TRUCK_PARAMS["steering_ratio"])
    features[:HISTORY_FRAME_COUNT, 2] = history_states[:, 3]
    features[:HISTORY_FRAME_COUNT, 3] = history_states[:, 4]
    features[:HISTORY_FRAME_COUNT, 4] = history_states[:, 5]
    features[HISTORY_FRAME_COUNT, 0] = current_control[3] + current_control[4]
    features[HISTORY_FRAME_COUNT, 1] = current_control[0] / float(TRUCK_PARAMS["steering_ratio"])
    features[HISTORY_FRAME_COUNT, 2] = current_state[3]
    features[HISTORY_FRAME_COUNT, 3] = current_state[4]
    features[HISTORY_FRAME_COUNT, 4] = current_state[5]
    return features


def build_force_query_times(dt_value: float) -> np.ndarray:
    query_times = np.asarray(FORCE_QUERY_TIME_FRACTIONS, dtype=np.float32) * float(dt_value)
    if float(np.max(query_times)) > MAX_FORCE_QUERY_TIME_S + 1.0e-6:
        raise ValueError(
            f"Force query time must be <= {MAX_FORCE_QUERY_TIME_S:.3f}s, got max {float(np.max(query_times)):.6f}s."
        )
    return query_times


def build_dense_state_times(dt_value: float) -> np.ndarray:
    return np.asarray(DENSE_STATE_TIME_FRACTIONS, dtype=np.float32) * float(dt_value)


def build_subintegration_trunk_features(query_time_s: float) -> np.ndarray:
    """Build the four RK stage query times needed to predict state at query_time_s."""
    query_times = np.asarray(RK_STAGE_TIME_FRACTIONS, dtype=np.float32) * float(query_time_s)
    if float(np.max(query_times)) > MAX_FORCE_QUERY_TIME_S + 1.0e-6:
        raise ValueError(
            f"Sub-integration query time must be <= {MAX_FORCE_QUERY_TIME_S:.3f}s, "
            f"got max {float(np.max(query_times)):.6f}s."
        )
    return query_times.reshape(-1, len(TRUNK_FEATURE_NAMES)).astype(np.float32)


def build_trunk_window_features(dt_value: float) -> np.ndarray:
    return build_force_query_times(dt_value).reshape(-1, len(TRUNK_FEATURE_NAMES)).astype(np.float32)


def build_force_query_index_table() -> tuple[tuple[int, ...], ...]:
    query_fractions = np.asarray(FORCE_QUERY_TIME_FRACTIONS, dtype=np.float64)
    index_table: list[tuple[int, ...]] = []
    for target_fraction in DENSE_STATE_TIME_FRACTIONS:
        stage_indices: list[int] = []
        for stage_fraction in RK_STAGE_TIME_FRACTIONS:
            required_fraction = float(target_fraction) * float(stage_fraction)
            matched = np.flatnonzero(np.isclose(query_fractions, required_fraction, rtol=0.0, atol=1.0e-8))
            if matched.size != 1:
                raise ValueError(
                    "FORCE_QUERY_TIME_FRACTIONS must contain every dense-state RK stage time. "
                    f"Missing fraction {required_fraction:.9f} for dense target {float(target_fraction):.9f}."
                )
            stage_indices.append(int(matched[0]))
        index_table.append(tuple(stage_indices))
    return tuple(index_table)


def build_dense_reference_states(
    current_state: np.ndarray,
    next_state: np.ndarray,
    query_times: np.ndarray,
    dt_value: float,
) -> np.ndarray:
    """Direct-fit style dense reference using fitted/interpolated body velocity.

    The external direct-fit preprocessing fits velocity/yaw-rate signals first and
    then integrates them with midpoint kinematics.  Training data here is already
    sampled at the fixed grid, so the dense points between two rows use the same
    midpoint integration idea with locally interpolated endpoint velocity.
    """
    dense_states: list[np.ndarray] = []
    safe_dt = max(float(dt_value), 1.0e-6)
    current = current_state.astype(np.float64)
    next_value = next_state.astype(np.float64)
    yaw0 = float(current[2])

    for query_time in query_times.astype(np.float64).tolist():
        alpha = float(np.clip(query_time / safe_dt, 0.0, 1.0))
        if np.isclose(alpha, 1.0):
            dense_states.append(next_state.astype(np.float32).copy())
            continue

        vx_t = (1.0 - alpha) * current[3] + alpha * next_value[3]
        vy_t = (1.0 - alpha) * current[4] + alpha * next_value[4]
        r_t = (1.0 - alpha) * current[5] + alpha * next_value[5]
        yawrate_mid = 0.5 * (current[5] + r_t)
        yaw_t = yaw0 + yawrate_mid * query_time
        yaw_mid = yaw0 + 0.5 * yawrate_mid * query_time
        vx_mid = 0.5 * (current[3] + vx_t)
        vy_mid = 0.5 * (current[4] + vy_t)
        x_t = current[0] + (np.cos(yaw_mid) * vx_mid - np.sin(yaw_mid) * vy_mid) * query_time
        y_t = current[1] + (np.sin(yaw_mid) * vx_mid + np.cos(yaw_mid) * vy_mid) * query_time
        dense_states.append(np.asarray([x_t, y_t, yaw_t, vx_t, vy_t, r_t], dtype=np.float32))

    return np.asarray(dense_states, dtype=np.float32)


def clamp_negative_vx_for_inference(states: np.ndarray) -> np.ndarray:
    clamped = np.asarray(states, dtype=np.float32).copy()
    clamped[..., 3] = np.maximum(clamped[..., 3], 0.0)
    return clamped


def wrap_state_error_inplace(state_error: np.ndarray) -> np.ndarray:
    state_error[:, 2] = wrap_angle_error_np(state_error[:, 2])
    return state_error


def build_window_dataset(
    dynamics: NominalTruckDynamics,
    segments: list[SegmentData],
    *,
    window_size: int,
    stride: int,
    fixed_dt_s: float,
    device: torch.device,
) -> WindowDatasetArrays:
    branch_list: list[np.ndarray] = []
    trunk_list: list[np.ndarray] = []
    initial_state_list: list[np.ndarray] = []
    control_list: list[np.ndarray] = []
    dt_list: list[np.ndarray] = []
    true_rollout_list: list[np.ndarray] = []
    dense_true_state_list: list[np.ndarray] = []
    nominal_rollout_list: list[np.ndarray] = []
    state_mask_list: list[np.ndarray] = []
    dense_state_mask_list: list[np.ndarray] = []
    transition_mask_list: list[np.ndarray] = []
    nominal_error_list: list[np.ndarray] = []
    true_derivative_list: list[np.ndarray] = []

    for segment in segments:
        total_transitions = int(segment.control_sequence.shape[0])
        window_starts = build_window_starts(total_transitions, window_size, stride)
        if not window_starts:
            continue

        current_indices = np.asarray([start + HISTORY_FRAME_COUNT for start in window_starts], dtype=np.int64)
        segment_current_states = segment.real_rollout[current_indices].astype(np.float32)
        segment_control_windows = segment.control_sequence[current_indices, None, :].astype(np.float32)
        segment_dt_windows = np.full((len(window_starts), 1), float(fixed_dt_s), dtype=np.float32)
        with torch.no_grad():
            nominal_tensor, _ = dynamics.rollout(
                torch.as_tensor(segment_current_states, dtype=torch.float32, device=device),
                torch.as_tensor(segment_control_windows, dtype=torch.float32, device=device),
                torch.as_tensor(segment_dt_windows, dtype=torch.float32, device=device),
                transition_mask=torch.ones((len(window_starts), 1), dtype=torch.bool, device=device),
            )
        segment_nominal_rollouts = nominal_tensor.detach().cpu().numpy().astype(np.float32)

        for window_position, start in enumerate(window_starts):
            current_index = start + HISTORY_FRAME_COUNT
            next_index = current_index + 1
            history_states = segment.real_rollout[start:current_index].astype(np.float32)
            history_controls = segment.control_sequence[start:current_index].astype(np.float32)
            current_state = segment.real_rollout[current_index].astype(np.float32)
            true_rollout_window = segment.real_rollout[current_index : next_index + 1].astype(np.float32)
            control_window = segment.control_sequence[current_index : current_index + 1].astype(np.float32)
            current_control = control_window[0]
            dt_window = np.asarray([float(fixed_dt_s)], dtype=np.float32)
            query_times = build_force_query_times(float(dt_window[0]))
            dense_state_times = build_dense_state_times(float(dt_window[0]))
            dense_true_state = build_dense_reference_states(
                current_state,
                true_rollout_window[-1],
                dense_state_times,
                float(dt_window[0]),
            )
            nominal_rollout_window = segment_nominal_rollouts[window_position]

            state_mask = np.ones((2,), dtype=np.bool_)
            dense_state_mask = np.ones((dense_state_times.shape[0],), dtype=np.bool_)
            transition_mask = np.ones((1,), dtype=np.bool_)

            nominal_error = (true_rollout_window - nominal_rollout_window).astype(np.float32)
            nominal_error[:, 2] = wrap_angle_error_np(nominal_error[:, 2])

            safe_dt = np.clip(dt_window.reshape(-1, 1), 1.0e-6, None)
            true_derivative = (true_rollout_window[1:] - true_rollout_window[:-1]) / safe_dt
            true_derivative[:, 2] = wrap_angle_error_np(true_rollout_window[1:, 2] - true_rollout_window[:-1, 2]) / safe_dt[:, 0]
            true_derivative = true_derivative.astype(np.float32)

            branch_list.append(build_branch_window_features(history_states, history_controls, current_state, current_control))
            trunk_list.append(build_trunk_window_features(float(dt_window[0])))
            initial_state_list.append(current_state.copy())
            control_list.append(control_window)
            dt_list.append(dt_window)
            true_rollout_list.append(true_rollout_window)
            dense_true_state_list.append(dense_true_state)
            nominal_rollout_list.append(nominal_rollout_window)
            state_mask_list.append(state_mask)
            dense_state_mask_list.append(dense_state_mask)
            transition_mask_list.append(transition_mask)
            nominal_error_list.append(nominal_error)
            true_derivative_list.append(true_derivative)

    if not branch_list:
        raise RuntimeError("No windows were produced from the given segments.")

    return WindowDatasetArrays(
        branch_raw=np.asarray(branch_list, dtype=np.float32),
        trunk_raw=np.asarray(trunk_list, dtype=np.float32),
        initial_state=np.asarray(initial_state_list, dtype=np.float32),
        control_seq=np.asarray(control_list, dtype=np.float32),
        dt_seq=np.asarray(dt_list, dtype=np.float32),
        true_rollout=np.asarray(true_rollout_list, dtype=np.float32),
        dense_true_state=np.asarray(dense_true_state_list, dtype=np.float32),
        nominal_rollout=np.asarray(nominal_rollout_list, dtype=np.float32),
        state_mask=np.asarray(state_mask_list, dtype=np.bool_),
        dense_state_mask=np.asarray(dense_state_mask_list, dtype=np.bool_),
        transition_mask=np.asarray(transition_mask_list, dtype=np.bool_),
        nominal_error=np.asarray(nominal_error_list, dtype=np.float32),
        true_derivative=np.asarray(true_derivative_list, dtype=np.float32),
    )


def compute_feature_context(raw_windows: np.ndarray, transition_mask: np.ndarray) -> dict[str, np.ndarray]:
    if transition_mask.shape == raw_windows.shape[:-1]:
        valid_samples = raw_windows[transition_mask]
    else:
        valid_samples = raw_windows.reshape(-1, raw_windows.shape[-1])
    if valid_samples.size == 0:
        valid_samples = raw_windows.reshape(-1, raw_windows.shape[-1])
    feature_mean = valid_samples.mean(axis=0).astype(np.float32)
    feature_std = valid_samples.std(axis=0).astype(np.float32)
    feature_scale = np.maximum(feature_std, 1.0e-3).astype(np.float32)
    return {
        "feature_mean": feature_mean,
        "feature_scale": feature_scale,
    }


def normalize_feature_windows(raw_windows: np.ndarray, context: dict[str, np.ndarray]) -> np.ndarray:
    if raw_windows.ndim == 2:
        mean_shape = (1, -1)
    elif raw_windows.ndim == 3:
        mean_shape = (1, 1, -1)
    else:
        raise ValueError(f"Expected feature windows with 2 or 3 dims, got shape {raw_windows.shape}")
    return ((raw_windows - context["feature_mean"].reshape(mean_shape)) / context["feature_scale"].reshape(mean_shape)).astype(np.float32)


def build_loss_context(
    nominal_error: np.ndarray,
    true_derivative: np.ndarray,
    state_mask: np.ndarray,
    transition_mask: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    valid_state_error = nominal_error[state_mask]
    valid_derivative = true_derivative[transition_mask]
    if valid_state_error.size == 0:
        valid_state_error = nominal_error.reshape(-1, nominal_error.shape[-1])
    if valid_derivative.size == 0:
        valid_derivative = true_derivative.reshape(-1, true_derivative.shape[-1])

    state_scale = np.sqrt(np.mean(valid_state_error ** 2, axis=0)).astype(np.float32)
    derivative_scale = np.sqrt(np.mean(valid_derivative ** 2, axis=0)).astype(np.float32)
    state_scale = np.maximum(state_scale, np.array([0.1, 0.1, np.deg2rad(0.5), 0.05, 0.05, np.deg2rad(1.0)], dtype=np.float32))
    derivative_scale = np.maximum(
        derivative_scale,
        np.array([0.1, 0.1, np.deg2rad(0.5), 0.05, 0.05, np.deg2rad(1.0)], dtype=np.float32),
    )
    channel_weight = np.array([STATE_LOSS_WEIGHTS[name] for name in STATE_NAMES], dtype=np.float32)

    return {
        "state_scale": torch.as_tensor(state_scale.reshape(1, 1, -1), dtype=torch.float32, device=device),
        "derivative_scale": torch.as_tensor(derivative_scale.reshape(1, 1, -1), dtype=torch.float32, device=device),
        "channel_weight": torch.as_tensor(channel_weight.reshape(1, 1, -1), dtype=torch.float32, device=device),
    }


def weighted_masked_mean_square(
    values: torch.Tensor,
    mask: torch.Tensor,
    sample_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    weights = mask.to(dtype=values.dtype)
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    if sample_weight is not None:
        sample_weights = sample_weight.to(dtype=values.dtype)
        while sample_weights.ndim < values.ndim:
            sample_weights = sample_weights.unsqueeze(-1)
        weights = weights * sample_weights
    numerator = torch.sum(values.square() * weights)
    denominator = torch.clamp(torch.sum(weights), min=1.0)
    return numerator / denominator


def masked_mean_square(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    return weighted_masked_mean_square(values, mask)


def smoothstep_torch(values: torch.Tensor, off_value: float, on_value: float) -> torch.Tensor:
    if on_value <= off_value:
        return (values >= on_value).to(dtype=values.dtype)
    normalized = torch.clamp((values - float(off_value)) / float(on_value - off_value), min=0.0, max=1.0)
    return normalized * normalized * (3.0 - 2.0 * normalized)


def current_road_wheel_angle(control: torch.Tensor) -> torch.Tensor:
    return control[..., 0] / float(TRUCK_PARAMS["steering_ratio"])


def current_rear_drive_torque_sum(control: torch.Tensor) -> torch.Tensor:
    return control[..., 3] + control[..., 4]


def compute_residual_gate(
    current_state: torch.Tensor,
    current_control: torch.Tensor,
    train_config: dict[str, float],
) -> torch.Tensor:
    if not bool(train_config.get("residual_gate_enabled", True)):
        return torch.ones(current_state.shape[:-1], dtype=current_state.dtype, device=current_state.device)

    speed = torch.sqrt(torch.clamp(current_state[..., 3].square() + current_state[..., 4].square(), min=0.0))
    yaw_rate_abs = torch.abs(current_state[..., 5])
    steer_abs = torch.abs(current_road_wheel_angle(current_control))
    torque_abs = torch.abs(current_rear_drive_torque_sum(current_control))

    speed_gate = smoothstep_torch(
        speed,
        float(train_config.get("residual_gate_speed_off_mps", DEFAULT_TRAIN_CONFIG["residual_gate_speed_off_mps"])),
        float(train_config.get("residual_gate_speed_on_mps", DEFAULT_TRAIN_CONFIG["residual_gate_speed_on_mps"])),
    )
    yaw_gate = smoothstep_torch(
        yaw_rate_abs,
        float(np.deg2rad(train_config.get("residual_gate_yawrate_off_degps", DEFAULT_TRAIN_CONFIG["residual_gate_yawrate_off_degps"]))),
        float(np.deg2rad(train_config.get("residual_gate_yawrate_on_degps", DEFAULT_TRAIN_CONFIG["residual_gate_yawrate_on_degps"]))),
    )
    steer_gate = smoothstep_torch(
        steer_abs,
        float(np.deg2rad(train_config.get("residual_gate_steer_off_deg", DEFAULT_TRAIN_CONFIG["residual_gate_steer_off_deg"]))),
        float(np.deg2rad(train_config.get("residual_gate_steer_on_deg", DEFAULT_TRAIN_CONFIG["residual_gate_steer_on_deg"]))),
    )
    torque_gate = smoothstep_torch(
        torque_abs,
        float(train_config.get("residual_gate_torque_off_nm", DEFAULT_TRAIN_CONFIG["residual_gate_torque_off_nm"])),
        float(train_config.get("residual_gate_torque_on_nm", DEFAULT_TRAIN_CONFIG["residual_gate_torque_on_nm"])),
    )
    gate = torch.maximum(torch.maximum(speed_gate, yaw_gate), torch.maximum(steer_gate, torque_gate))
    gate_min = float(train_config.get("residual_gate_min", DEFAULT_TRAIN_CONFIG["residual_gate_min"]))
    gate_min = float(np.clip(gate_min, 0.0, 1.0))
    return gate_min + (1.0 - gate_min) * gate


def compute_quiet_lateral_weight(
    current_state: torch.Tensor,
    current_control: torch.Tensor,
    train_config: dict[str, float],
) -> torch.Tensor:
    yaw_rate_abs = torch.abs(current_state[..., 5])
    steer_abs = torch.abs(current_road_wheel_angle(current_control))
    yaw_gate = smoothstep_torch(
        yaw_rate_abs,
        float(np.deg2rad(train_config.get("residual_gate_yawrate_off_degps", DEFAULT_TRAIN_CONFIG["residual_gate_yawrate_off_degps"]))),
        float(np.deg2rad(train_config.get("residual_gate_yawrate_on_degps", DEFAULT_TRAIN_CONFIG["residual_gate_yawrate_on_degps"]))),
    )
    steer_gate = smoothstep_torch(
        steer_abs,
        float(np.deg2rad(train_config.get("residual_gate_steer_off_deg", DEFAULT_TRAIN_CONFIG["residual_gate_steer_off_deg"]))),
        float(np.deg2rad(train_config.get("residual_gate_steer_on_deg", DEFAULT_TRAIN_CONFIG["residual_gate_steer_on_deg"]))),
    )
    lateral_activity = torch.maximum(yaw_gate, steer_gate)
    return torch.clamp(1.0 - lateral_activity, min=0.0, max=1.0)


def apply_residual_gate(force_residual: torch.Tensor, residual_gate: torch.Tensor) -> torch.Tensor:
    gate = residual_gate.to(dtype=force_residual.dtype)
    while gate.ndim < force_residual.ndim:
        gate = gate.unsqueeze(-1)
    return force_residual * gate


def wrap_yaw_in_state(state: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [
            state[..., :2],
            wrap_angle_error_torch(state[..., 2]).unsqueeze(-1),
            state[..., 3:],
        ],
        dim=-1,
    )


def clamp_negative_vx_torch(state: torch.Tensor) -> torch.Tensor:
    return torch.cat(
        [
            state[..., :3],
            torch.clamp(state[..., 3], min=0.0).unsqueeze(-1),
            state[..., 4:],
        ],
        dim=-1,
    )


def integrate_three_eighths_with_stage_forces(
    dynamics: NominalTruckDynamics,
    initial_state: torch.Tensor,
    control: torch.Tensor,
    horizon_dt: torch.Tensor,
    stage_forces: torch.Tensor,
) -> torch.Tensor:
    """Integrate one horizon with 3/8 RK using four force queries inside that horizon."""
    if stage_forces.ndim != 3 or stage_forces.shape[1] != len(RK_STAGE_TIME_FRACTIONS):
        raise ValueError(
            "Expected stage_forces shape [batch, 4, force_dim], "
            f"got {tuple(stage_forces.shape)}."
        )

    k1, _ = dynamics.derivatives(initial_state, control, stage_forces[:, 0])
    state_t1 = clamp_negative_vx_torch(wrap_yaw_in_state(initial_state + (horizon_dt / 3.0) * k1))

    k2, _ = dynamics.derivatives(state_t1, control, stage_forces[:, 1])
    state_t2 = clamp_negative_vx_torch(wrap_yaw_in_state(initial_state + horizon_dt * (-k1 / 3.0 + k2)))

    k3, _ = dynamics.derivatives(state_t2, control, stage_forces[:, 2])
    state_t3 = clamp_negative_vx_torch(wrap_yaw_in_state(initial_state + horizon_dt * (k1 - k2 + k3)))

    k4, _ = dynamics.derivatives(state_t3, control, stage_forces[:, 3])
    return clamp_negative_vx_torch(wrap_yaw_in_state(initial_state + horizon_dt * (k1 + 3.0 * k2 + 3.0 * k3 + k4) / 8.0))


def rollout_one_step_with_time_query_forces(
    dynamics: NominalTruckDynamics,
    initial_state: torch.Tensor,
    control_seq: torch.Tensor,
    dt_seq: torch.Tensor,
    force_residual: torch.Tensor,
    transition_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if force_residual.shape[1] != len(FORCE_QUERY_TIME_FRACTIONS):
        raise ValueError(
            f"Expected {len(FORCE_QUERY_TIME_FRACTIONS)} force query outputs, got {force_residual.shape[1]}."
        )

    control = control_seq[:, 0]
    dt = torch.clamp(dt_seq[:, 0:1], min=1.0e-6)
    valid = transition_mask[:, 0:1].to(dtype=initial_state.dtype)
    force_index_table = build_force_query_index_table()
    dense_state_steps: list[torch.Tensor] = []
    for target_fraction, stage_indices in zip(DENSE_STATE_TIME_FRACTIONS, force_index_table, strict=False):
        horizon_dt = dt * float(target_fraction)
        stage_forces = torch.stack([force_residual[:, index] for index in stage_indices], dim=1)
        dense_state_steps.append(
            integrate_three_eighths_with_stage_forces(
                dynamics,
                initial_state,
                control,
                horizon_dt,
                stage_forces,
            )
        )

    dense_states = torch.stack(dense_state_steps, dim=1)
    dense_states = clamp_negative_vx_torch(dense_states)
    next_state = clamp_negative_vx_torch(dense_states[:, -1])

    next_state = valid * next_state + (1.0 - valid) * initial_state
    dense_states = valid.unsqueeze(1) * dense_states + (1.0 - valid.unsqueeze(1)) * initial_state.unsqueeze(1)
    derivative = (next_state - initial_state) / dt
    derivative = derivative.clone()
    derivative[:, 2] = wrap_angle_error_torch(next_state[:, 2] - initial_state[:, 2]) / dt[:, 0]
    derivative = valid.unsqueeze(1) * derivative.unsqueeze(1)
    rollout = torch.stack([initial_state, next_state], dim=1)
    return rollout, derivative, dense_states


def compute_loss_components(
    predicted_rollout: torch.Tensor,
    predicted_derivative: torch.Tensor,
    predicted_dense_state: torch.Tensor,
    true_rollout: torch.Tensor,
    dense_true_state: torch.Tensor,
    dt_seq: torch.Tensor,
    force_residual: torch.Tensor,
    raw_force_residual: torch.Tensor,
    quiet_lateral_weight: torch.Tensor,
    force_scale: torch.Tensor,
    state_mask: torch.Tensor,
    dense_state_mask: torch.Tensor,
    transition_mask: torch.Tensor,
    loss_context: dict[str, torch.Tensor],
    train_config: dict[str, float],
) -> dict[str, torch.Tensor]:
    state_error = predicted_rollout - true_rollout
    state_error = state_error.clone()
    state_error[:, :, 2] = wrap_angle_error_torch(state_error[:, :, 2])
    weighted_state_error = (state_error / loss_context["state_scale"]) * loss_context["channel_weight"]
    state_loss = masked_mean_square(weighted_state_error, state_mask)

    dense_state_error = predicted_dense_state - dense_true_state
    dense_state_error = dense_state_error.clone()
    dense_state_error[:, :, 2] = wrap_angle_error_torch(dense_state_error[:, :, 2])
    weighted_dense_state_error = (dense_state_error / loss_context["state_scale"]) * loss_context["channel_weight"]
    dense_state_loss = masked_mean_square(weighted_dense_state_error, dense_state_mask)

    derivative_loss_weight = float(train_config["derivative_loss_weight"])
    if derivative_loss_weight > 0.0:
        safe_dt = torch.clamp(dt_seq.unsqueeze(-1), min=1.0e-6)
        true_derivative = (true_rollout[:, 1:] - true_rollout[:, :-1]) / safe_dt
        true_derivative = true_derivative.clone()
        true_derivative[:, :, 2] = wrap_angle_error_torch(true_rollout[:, 1:, 2] - true_rollout[:, :-1, 2]) / safe_dt[:, :, 0]
        derivative_error = predicted_derivative - true_derivative
        weighted_derivative_error = (derivative_error / loss_context["derivative_scale"]) * loss_context["channel_weight"]
        derivative_loss = masked_mean_square(weighted_derivative_error, transition_mask)
    else:
        derivative_loss = torch.zeros((), dtype=predicted_rollout.dtype, device=predicted_rollout.device)

    force_query_mask = torch.ones(raw_force_residual.shape[:2], dtype=torch.bool, device=raw_force_residual.device)
    scaled_force = raw_force_residual / torch.clamp(force_scale, min=1.0)
    reg_channel_weight = torch.as_tensor(
        train_config.get("force_reg_channel_weights", [1.0, 1.0, 1.0]),
        dtype=scaled_force.dtype,
        device=scaled_force.device,
    ).view(1, 1, -1)
    if reg_channel_weight.shape[-1] != scaled_force.shape[-1]:
        raise ValueError(
            f"Expected {scaled_force.shape[-1]} force_reg_channel_weights, got "
            f"{reg_channel_weight.shape[-1]}."
        )
    force_reg_by_channel = torch.mean(scaled_force.square(), dim=(0, 1))
    force_reg = masked_mean_square(scaled_force * torch.sqrt(reg_channel_weight), force_query_mask)

    if raw_force_residual.shape[1] > 1:
        smooth_force = raw_force_residual[:, 1:] - raw_force_residual[:, :-1]
        smooth_mask = torch.ones(smooth_force.shape[:2], dtype=torch.bool, device=raw_force_residual.device)
        scaled_smooth_force = smooth_force / torch.clamp(force_scale, min=1.0)
        smooth_channel_weight = torch.as_tensor(
            train_config.get("force_smooth_channel_weights", [1.0, 1.0, 1.0]),
            dtype=scaled_smooth_force.dtype,
            device=scaled_smooth_force.device,
        ).view(1, 1, -1)
        if smooth_channel_weight.shape[-1] != scaled_smooth_force.shape[-1]:
            raise ValueError(
                f"Expected {scaled_smooth_force.shape[-1]} force_smooth_channel_weights, got "
                f"{smooth_channel_weight.shape[-1]}."
            )
        force_smooth_by_channel = torch.mean(scaled_smooth_force.square(), dim=(0, 1))
        force_smooth = masked_mean_square(scaled_smooth_force * torch.sqrt(smooth_channel_weight), smooth_mask)
    else:
        force_smooth = torch.zeros((), dtype=raw_force_residual.dtype, device=raw_force_residual.device)
        force_smooth_by_channel = torch.zeros(
            (raw_force_residual.shape[-1],),
            dtype=raw_force_residual.dtype,
            device=raw_force_residual.device,
        )

    quiet_vyr_constraint_weight = float(train_config.get("quiet_vyr_constraint_weight", 0.0))
    quiet_force_constraint_weight = float(train_config.get("quiet_force_constraint_weight", 0.0))
    quiet_vyr_constraint = torch.zeros((), dtype=predicted_rollout.dtype, device=predicted_rollout.device)
    quiet_force_constraint = torch.zeros((), dtype=predicted_rollout.dtype, device=predicted_rollout.device)
    if quiet_vyr_constraint_weight > 0.0:
        vyr_channel_weight = torch.as_tensor(
            train_config.get("quiet_vyr_channel_weights", DEFAULT_TRAIN_CONFIG["quiet_vyr_channel_weights"]),
            dtype=state_error.dtype,
            device=state_error.device,
        ).view(1, 1, -1)
        if vyr_channel_weight.shape[-1] != 2:
            raise ValueError(f"Expected two quiet_vyr_channel_weights for [vy, r], got {vyr_channel_weight.shape[-1]}.")
        vyr_indices = torch.as_tensor([STATE_NAMES.index("vy"), STATE_NAMES.index("r")], dtype=torch.long, device=state_error.device)
        vyr_state_error = torch.index_select(state_error[:, 1:], dim=-1, index=vyr_indices)
        vyr_dense_error = torch.index_select(dense_state_error, dim=-1, index=vyr_indices)
        vyr_state_scale = torch.index_select(loss_context["state_scale"], dim=-1, index=vyr_indices)
        weighted_vyr_state_error = (vyr_state_error / vyr_state_scale) * torch.sqrt(vyr_channel_weight)
        weighted_vyr_dense_error = (vyr_dense_error / vyr_state_scale) * torch.sqrt(vyr_channel_weight)
        next_state_mask = state_mask[:, 1:]
        quiet_next_loss = weighted_masked_mean_square(weighted_vyr_state_error, next_state_mask, quiet_lateral_weight)
        quiet_dense_loss = weighted_masked_mean_square(weighted_vyr_dense_error, dense_state_mask, quiet_lateral_weight)
        quiet_vyr_constraint = 0.5 * (quiet_next_loss + quiet_dense_loss)

    if quiet_force_constraint_weight > 0.0:
        quiet_force_channel_weight = torch.as_tensor(
            train_config.get("quiet_force_channel_weights", DEFAULT_TRAIN_CONFIG["quiet_force_channel_weights"]),
            dtype=scaled_force.dtype,
            device=scaled_force.device,
        ).view(1, 1, -1)
        if quiet_force_channel_weight.shape[-1] != scaled_force.shape[-1]:
            raise ValueError(
                f"Expected {scaled_force.shape[-1]} quiet_force_channel_weights, got "
                f"{quiet_force_channel_weight.shape[-1]}."
            )
        quiet_scaled_force = scaled_force * torch.sqrt(quiet_force_channel_weight)
        quiet_force_constraint = weighted_masked_mean_square(quiet_scaled_force, force_query_mask, quiet_lateral_weight)

    total_loss = (
        float(train_config["state_loss_weight"]) * state_loss
        + float(train_config["dense_state_loss_weight"]) * dense_state_loss
        + derivative_loss_weight * derivative_loss
        + float(train_config["force_reg_weight"]) * force_reg
        + float(train_config["force_smooth_weight"]) * force_smooth
        + quiet_vyr_constraint_weight * quiet_vyr_constraint
        + quiet_force_constraint_weight * quiet_force_constraint
    )
    return {
        "total_loss": total_loss,
        "state_loss": state_loss,
        "dense_state_loss": dense_state_loss,
        "derivative_loss": derivative_loss,
        "force_reg": force_reg,
        "force_smooth": force_smooth,
        "quiet_vyr_constraint": quiet_vyr_constraint,
        "quiet_force_constraint": quiet_force_constraint,
        "force_reg_fx": force_reg_by_channel[0],
        "force_reg_fy": force_reg_by_channel[1],
        "force_reg_mz": force_reg_by_channel[2],
        "force_smooth_fx": force_smooth_by_channel[0],
        "force_smooth_fy": force_smooth_by_channel[1],
        "force_smooth_mz": force_smooth_by_channel[2],
        "state_error": state_error,
    }


def run_epoch(
    model: PhysicsInformedDeepONet,
    dynamics: NominalTruckDynamics,
    loader: DataLoader,
    device: torch.device,
    loss_context: dict[str, torch.Tensor],
    train_config: dict[str, float],
    optimizer: torch.optim.Optimizer | None,
    max_train_steps: int | None = None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(mode=is_train)
    max_train_steps = None if max_train_steps is None or int(max_train_steps) <= 0 else int(max_train_steps)

    totals = {
        "total_loss": 0.0,
        "state_loss": 0.0,
        "dense_state_loss": 0.0,
        "derivative_loss": 0.0,
        "force_reg": 0.0,
        "force_smooth": 0.0,
        "quiet_vyr_constraint": 0.0,
        "quiet_force_constraint": 0.0,
        "force_reg_fx": 0.0,
        "force_reg_fy": 0.0,
        "force_reg_mz": 0.0,
        "force_smooth_fx": 0.0,
        "force_smooth_fy": 0.0,
        "force_smooth_mz": 0.0,
        "residual_gate_mean": 0.0,
        "quiet_lateral_mean": 0.0,
    }
    sample_count = 0
    state_sq_sum = torch.zeros(len(STATE_NAMES), dtype=torch.float32, device=device)
    state_count = torch.zeros(len(STATE_NAMES), dtype=torch.float32, device=device)
    grad_norm_sum = 0.0
    optimizer_steps = 0

    for (
        branch_batch,
        trunk_batch,
        initial_state_batch,
        control_seq_batch,
        dt_seq_batch,
        true_rollout_batch,
        dense_true_state_batch,
        state_mask_batch,
        dense_state_mask_batch,
        transition_mask_batch,
    ) in loader:
        branch_batch = branch_batch.to(device)
        trunk_batch = trunk_batch.to(device)
        initial_state_batch = initial_state_batch.to(device)
        control_seq_batch = control_seq_batch.to(device)
        dt_seq_batch = dt_seq_batch.to(device)
        true_rollout_batch = true_rollout_batch.to(device)
        dense_true_state_batch = dense_true_state_batch.to(device)
        state_mask_batch = state_mask_batch.to(device)
        dense_state_mask_batch = dense_state_mask_batch.to(device)
        transition_mask_batch = transition_mask_batch.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        raw_force_residual = model(branch_batch, trunk_batch)
        current_control_batch = control_seq_batch[:, 0]
        residual_gate = compute_residual_gate(initial_state_batch, current_control_batch, train_config)
        quiet_lateral_weight = compute_quiet_lateral_weight(initial_state_batch, current_control_batch, train_config)
        force_residual = apply_residual_gate(raw_force_residual, residual_gate)
        predicted_rollout, predicted_derivative, predicted_dense_state = rollout_one_step_with_time_query_forces(
            dynamics,
            initial_state_batch,
            control_seq_batch,
            dt_seq_batch,
            force_residual,
            transition_mask_batch,
        )
        loss_parts = compute_loss_components(
            predicted_rollout,
            predicted_derivative,
            predicted_dense_state,
            true_rollout_batch,
            dense_true_state_batch,
            dt_seq_batch,
            force_residual,
            raw_force_residual,
            quiet_lateral_weight,
            model.force_scale,
            state_mask_batch,
            dense_state_mask_batch,
            transition_mask_batch,
            loss_context,
            train_config,
        )

        batch_size = int(branch_batch.shape[0])
        if is_train:
            loss_parts["total_loss"].backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_config["gradient_clip_norm"]))
            optimizer.step()
            optimizer_steps += 1
            grad_norm_sum += float(grad_norm.item()) * batch_size

        sample_count += batch_size
        for key in totals:
            if key == "residual_gate_mean":
                totals[key] += float(torch.mean(residual_gate).item()) * batch_size
            elif key == "quiet_lateral_mean":
                totals[key] += float(torch.mean(quiet_lateral_weight).item()) * batch_size
            else:
                totals[key] += float(loss_parts[key].item()) * batch_size

        state_error = loss_parts["state_error"]
        state_error_sq = state_error.square() * state_mask_batch.unsqueeze(-1).to(dtype=state_error.dtype)
        state_sq_sum += torch.sum(state_error_sq, dim=(0, 1))
        state_count += torch.sum(state_mask_batch.unsqueeze(-1).to(dtype=state_error.dtype), dim=(0, 1))
        if is_train and max_train_steps is not None and optimizer_steps >= max_train_steps:
            break

    if sample_count <= 0:
        raise RuntimeError("Epoch saw zero samples.")

    rmse = torch.sqrt(torch.clamp(state_sq_sum / torch.clamp(state_count, min=1.0), min=0.0)).detach().cpu().numpy()
    metrics = {key: value / sample_count for key, value in totals.items()}
    metrics["grad_norm"] = grad_norm_sum / sample_count if is_train else float("nan")
    metrics["optimizer_steps"] = float(optimizer_steps)
    for name, value in zip(STATE_NAMES, rmse, strict=False):
        metrics[f"{name}_rmse"] = float(value)
    return metrics


def build_dataloaders(
    train_windows: WindowDatasetArrays,
    val_windows: WindowDatasetArrays,
    train_config: dict[str, float],
    branch_context: dict[str, np.ndarray],
    trunk_context: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[DataLoader, DataLoader]:
    train_loader = DataLoader(
        TensorDataset(
            torch.as_tensor(normalize_feature_windows(train_windows.branch_raw, branch_context), dtype=torch.float32),
            torch.as_tensor(normalize_feature_windows(train_windows.trunk_raw, trunk_context), dtype=torch.float32),
            torch.as_tensor(train_windows.initial_state, dtype=torch.float32),
            torch.as_tensor(train_windows.control_seq, dtype=torch.float32),
            torch.as_tensor(train_windows.dt_seq, dtype=torch.float32),
            torch.as_tensor(train_windows.true_rollout, dtype=torch.float32),
            torch.as_tensor(train_windows.dense_true_state, dtype=torch.float32),
            torch.as_tensor(train_windows.state_mask, dtype=torch.bool),
            torch.as_tensor(train_windows.dense_state_mask, dtype=torch.bool),
            torch.as_tensor(train_windows.transition_mask, dtype=torch.bool),
        ),
        batch_size=min(int(train_config["batch_size"]), train_windows.branch_raw.shape[0]),
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    val_loader = DataLoader(
        TensorDataset(
            torch.as_tensor(normalize_feature_windows(val_windows.branch_raw, branch_context), dtype=torch.float32),
            torch.as_tensor(normalize_feature_windows(val_windows.trunk_raw, trunk_context), dtype=torch.float32),
            torch.as_tensor(val_windows.initial_state, dtype=torch.float32),
            torch.as_tensor(val_windows.control_seq, dtype=torch.float32),
            torch.as_tensor(val_windows.dt_seq, dtype=torch.float32),
            torch.as_tensor(val_windows.true_rollout, dtype=torch.float32),
            torch.as_tensor(val_windows.dense_true_state, dtype=torch.float32),
            torch.as_tensor(val_windows.state_mask, dtype=torch.bool),
            torch.as_tensor(val_windows.dense_state_mask, dtype=torch.bool),
            torch.as_tensor(val_windows.transition_mask, dtype=torch.bool),
        ),
        batch_size=min(int(train_config["batch_size"]), val_windows.branch_raw.shape[0]),
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )
    return train_loader, val_loader


def build_model(window_size: int, model_config: dict[str, object]) -> PhysicsInformedDeepONet:
    if int(window_size) != HISTORY_FRAME_COUNT + 2:
        raise ValueError(f"Expected window_size={HISTORY_FRAME_COUNT + 2}, got {window_size}")
    wheel_base = float(TRUCK_PARAMS["L_t"])
    force_scale_factors = model_config.get("force_scale_factors", DEFAULT_MODEL_CONFIG["force_scale_factors"])
    if len(force_scale_factors) != 3:
        raise ValueError(f"Expected three force_scale_factors, got {force_scale_factors}")
    force_scale = [
        float(force_scale_factors[0]) * float(TRUCK_PARAMS["m_t"]) * 9.81,
        float(force_scale_factors[1]) * float(TRUCK_PARAMS["m_t"]) * 9.81,
        float(force_scale_factors[2]) * float(TRUCK_PARAMS["m_t"]) * 9.81 * wheel_base,
    ]
    return PhysicsInformedDeepONet(
        branch_window_size=BRANCH_FRAME_COUNT,
        branch_input_dim=len(BRANCH_FEATURE_NAMES),
        trunk_input_dim=len(TRUNK_FEATURE_NAMES),
        latent_dim=int(model_config["latent_dim"]),
        branch_hidden_dims=[int(value) for value in model_config["branch_hidden_dims"]],
        trunk_hidden_dims=[int(value) for value in model_config["trunk_hidden_dims"]],
        force_scale=force_scale,
        dropout=float(model_config["dropout"]),
    )


def plot_training_history(history: dict[str, list[float]], output_path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(10, 9), sharex=True)
    axes[0].plot(history["train_total"], label="train_total", linewidth=1.6)
    axes[0].plot(history["val_total"], label="val_total", linewidth=1.6)
    axes[0].plot(history["train_state"], label="train_state", linewidth=1.2, linestyle="--")
    axes[0].plot(history["val_state"], label="val_state", linewidth=1.2, linestyle="--")
    if "train_dense_state" in history and "val_dense_state" in history:
        axes[0].plot(history["train_dense_state"], label="train_dense_state", linewidth=1.1, linestyle=":")
        axes[0].plot(history["val_dense_state"], label="val_dense_state", linewidth=1.1, linestyle=":")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(loc="best")

    for name in STATE_NAMES:
        values = history[f"val_{name}_rmse"]
        if name == "yaw" or name == "r":
            values = [float(np.rad2deg(value)) for value in values]
        axes[1].plot(values, label=f"val_{name}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation RMSE")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(loc="best", ncol=3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_log_loss_history(history: dict[str, list[float]], output_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    loss_keys = [
        "train_total",
        "val_total",
        "train_state",
        "val_state",
        "train_dense_state",
        "val_dense_state",
        "train_derivative",
        "val_derivative",
    ]
    for key in loss_keys:
        if key not in history:
            continue
        values = np.asarray(history[key], dtype=np.float64)
        if values.size == 0:
            continue
        epochs = np.arange(1, values.size + 1)
        finite_positive = np.isfinite(values) & (values > 0.0)
        if not np.any(finite_positive):
            continue
        ax.plot(epochs[finite_positive], np.log10(values[finite_positive]), label=key, linewidth=1.3)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("log10(loss)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="best", ncol=2)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_training_history(history: dict[str, list[float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output_path, index=False, encoding="utf-8-sig")


def pad_history_lengths(history: dict[str, list[float]]) -> None:
    max_length = max((len(values) for values in history.values()), default=0)
    for values in history.values():
        if len(values) < max_length:
            values.extend([float("nan")] * (max_length - len(values)))


def get_current_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    return float(optimizer.param_groups[0]["lr"])


def build_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    train_config: dict[str, float],
    target_epochs: int,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    scheduler_name = str(train_config.get("lr_scheduler", "cosine")).lower()
    if scheduler_name in {"", "none", "off", "disable", "disabled"}:
        return None
    if scheduler_name != "cosine":
        raise ValueError(f"Unsupported lr_scheduler={scheduler_name!r}. Supported values: cosine, none.")
    min_learning_rate = float(train_config.get("min_learning_rate", 1.0e-5))
    return torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(1, int(target_epochs)),
        eta_min=min_learning_rate,
    )


def default_latest_checkpoint_path(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_name(f"{checkpoint_path.stem}_latest{checkpoint_path.suffix}")


def clone_loaded_state_dict(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in state_dict.items()}


def migrate_force_head_state_dict(state_dict: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], bool]:
    migrated = clone_loaded_state_dict(state_dict)
    old_weight = migrated.pop("force_head.weight", None)
    old_bias = migrated.pop("force_head.bias", None)
    if old_weight is None and old_bias is None:
        return migrated, False
    if old_weight is None or old_bias is None:
        raise ValueError("Checkpoint has an incomplete legacy force_head; both weight and bias are required.")
    if old_weight.shape[0] != len(FORCE_RESIDUAL_NAMES) or old_bias.shape[0] != len(FORCE_RESIDUAL_NAMES):
        raise ValueError(
            "Legacy force_head shape does not match [Fx, Fy, Mz] residual layout: "
            f"weight={tuple(old_weight.shape)}, bias={tuple(old_bias.shape)}."
        )
    for index, head_name in enumerate(("fx", "fy", "mz")):
        migrated[f"force_heads.{head_name}.weight"] = old_weight[index : index + 1].detach().cpu().clone()
        migrated[f"force_heads.{head_name}.bias"] = old_bias[index : index + 1].detach().cpu().clone()
    return migrated, True


def load_model_state_dict_compatible(model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> bool:
    migrated_state_dict, migrated = migrate_force_head_state_dict(state_dict)
    model.load_state_dict(migrated_state_dict)
    return migrated


def save_checkpoint_payload(payload: dict[str, object], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = output_path.with_name(f"{output_path.name}.tmp")
    torch.save(payload, temp_path)
    temp_path.replace(output_path)


def build_checkpoint_payload(
    model: PhysicsInformedDeepONet,
    branch_context: dict[str, np.ndarray],
    trunk_context: dict[str, np.ndarray],
    loss_context: dict[str, torch.Tensor],
    model_config: dict[str, object],
    train_config: dict[str, float],
    best_val_loss: float,
    *,
    best_selection_score: float | None = None,
    best_open_loop_score: float | None = None,
    best_epoch: int | None = None,
    current_epoch: int | None = None,
    completed_optimizer_steps: int | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None = None,
    history: dict[str, list[float]] | None = None,
    best_state_dict: dict[str, torch.Tensor] | None = None,
) -> dict[str, object]:
    payload: dict[str, object] = {
        "model_type": "pi_deeponet_no_trailer_truck_history_force",
        "operator_form": "history_branch_time_trunk_query_force",
        "force_head_type": "split_fx_fy_mz",
        "history_frame_count": int(HISTORY_FRAME_COUNT),
        "branch_frame_count": int(BRANCH_FRAME_COUNT),
        "force_query_time_fractions": list(FORCE_QUERY_TIME_FRACTIONS),
        "dense_state_time_fractions": list(DENSE_STATE_TIME_FRACTIONS),
        "rk_stage_time_fractions": list(RK_STAGE_TIME_FRACTIONS),
        "fixed_dt_s": float(train_config.get("fixed_dt_s", FIXED_TIME_STEP_S)),
        "window_definition": (
            "11 contiguous rows: 9 history rows, current control/state appended to branch, "
            "1 next-state supervision row; dense states are computed by sub-RK integration."
        ),
        "state_dict": clone_state_dict(model),
        "model_config": dict(model_config),
        "train_config": dict(train_config),
        "truck_params": dict(TRUCK_PARAMS),
        "branch_feature_names": list(BRANCH_FEATURE_NAMES),
        "trunk_feature_names": list(TRUNK_FEATURE_NAMES),
        "force_residual_names": list(FORCE_RESIDUAL_NAMES),
        "branch_context": {key: value.astype(np.float32) for key, value in branch_context.items()},
        "trunk_context": {key: value.astype(np.float32) for key, value in trunk_context.items()},
        "loss_context": {
            "state_scale": loss_context["state_scale"].detach().cpu().numpy().reshape(-1).astype(np.float32),
            "derivative_scale": loss_context["derivative_scale"].detach().cpu().numpy().reshape(-1).astype(np.float32),
            "channel_weight": loss_context["channel_weight"].detach().cpu().numpy().reshape(-1).astype(np.float32),
        },
        "best_val_loss": float(best_val_loss),
    }
    if best_selection_score is not None:
        payload["best_selection_score"] = float(best_selection_score)
    if best_open_loop_score is not None:
        payload["best_open_loop_score"] = float(best_open_loop_score)
    if best_epoch is not None:
        payload["best_epoch"] = int(best_epoch)
    if current_epoch is not None:
        payload["current_epoch"] = int(current_epoch)
    if completed_optimizer_steps is not None:
        payload["completed_optimizer_steps"] = int(completed_optimizer_steps)
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if scheduler is not None:
        payload["scheduler_state_dict"] = scheduler.state_dict()
    if history is not None:
        payload["history"] = {key: [float(item) for item in values] for key, values in history.items()}
    if best_state_dict is not None:
        payload["best_state_dict"] = clone_loaded_state_dict(best_state_dict)
    return payload


def validate_checkpoint_feature_layout(payload: dict[str, object]) -> None:
    checkpoint_branch_names = list(payload.get("branch_feature_names", []))
    checkpoint_trunk_names = list(payload.get("trunk_feature_names", []))
    expected_branch_names = list(BRANCH_FEATURE_NAMES)
    expected_trunk_names = list(TRUNK_FEATURE_NAMES)
    checkpoint_branch_frame_count = payload.get("branch_frame_count")
    checkpoint_force_fractions = payload.get("force_query_time_fractions")

    if checkpoint_branch_names != expected_branch_names or checkpoint_trunk_names != expected_trunk_names:
        raise ValueError(
            "Checkpoint feature layout does not match the current history-force DeepONet architecture. "
            f"Expected branch={expected_branch_names}, trunk={expected_trunk_names}; "
            f"got branch={checkpoint_branch_names}, trunk={checkpoint_trunk_names}. "
            "Please retrain or use a checkpoint produced by the same feature definition."
        )
    if checkpoint_branch_frame_count is None:
        raise ValueError(
            "Checkpoint is missing branch_frame_count metadata. "
            "It was likely produced before the current-control branch update; please retrain."
        )
    if int(checkpoint_branch_frame_count) != BRANCH_FRAME_COUNT:
        raise ValueError(
            "Checkpoint branch frame count does not match the current history-force DeepONet architecture. "
            f"Expected branch_frame_count={BRANCH_FRAME_COUNT}; got {checkpoint_branch_frame_count}. "
            "Please retrain or use a checkpoint produced by the same branch definition."
        )
    if checkpoint_force_fractions is None:
        raise ValueError(
            "Checkpoint is missing force_query_time_fractions metadata. "
            "It was likely produced before dense sub-RK time queries were added; please retrain."
        )
    checkpoint_force_fractions_array = np.asarray(checkpoint_force_fractions, dtype=np.float64)
    expected_force_fractions_array = np.asarray(FORCE_QUERY_TIME_FRACTIONS, dtype=np.float64)
    if checkpoint_force_fractions_array.shape != expected_force_fractions_array.shape or not np.allclose(
        checkpoint_force_fractions_array,
        expected_force_fractions_array,
        rtol=0.0,
        atol=1.0e-8,
    ):
        raise ValueError(
            "Checkpoint force-query time layout does not match the current dense sub-RK architecture. "
            f"Expected fractions={list(FORCE_QUERY_TIME_FRACTIONS)}; got {checkpoint_force_fractions}. "
            "Please retrain or use a checkpoint produced by the same query-time definition."
        )


def load_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[PhysicsInformedDeepONet, dict[str, object]]:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    validate_checkpoint_feature_layout(payload)
    model_config = payload["model_config"]
    train_config = payload["train_config"]
    model = build_model(int(train_config["window_size"]), model_config)
    load_model_state_dict_compatible(model, payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def evaluate_open_loop_on_segment(
    dynamics: NominalTruckDynamics,
    model: PhysicsInformedDeepONet,
    payload: dict[str, object],
    segment: SegmentData,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    branch_context = payload["branch_context"]
    trunk_context = payload["trunk_context"]
    train_config = payload.get("train_config", {})
    window_size = int(train_config.get("window_size", HISTORY_FRAME_COUNT + 2))
    if window_size != HISTORY_FRAME_COUNT + 2:
        raise ValueError(f"Expected checkpoint window_size={HISTORY_FRAME_COUNT + 2}, got {window_size}")

    fixed_dt_s = float(payload.get("fixed_dt_s", train_config.get("fixed_dt_s", FIXED_TIME_STEP_S)))
    fixed_dt = np.asarray([fixed_dt_s], dtype=np.float32)
    total_transitions = int(segment.control_sequence.shape[0])
    if total_transitions < HISTORY_FRAME_COUNT + 1:
        raise ValueError(
            f"Segment {segment.segment_name} is too short for history-force inference: "
            f"needs at least {HISTORY_FRAME_COUNT + 2} rows, got {segment.real_rollout.shape[0]}."
        )

    warmup_state_count = HISTORY_FRAME_COUNT + 1
    nominal_rollout = np.zeros_like(segment.real_rollout, dtype=np.float32)
    corrected_rollout = np.zeros_like(segment.real_rollout, dtype=np.float32)
    nominal_rollout[:warmup_state_count] = segment.real_rollout[:warmup_state_count].astype(np.float32)
    corrected_rollout[:warmup_state_count] = segment.real_rollout[:warmup_state_count].astype(np.float32)

    for current_index in range(HISTORY_FRAME_COUNT, total_transitions):
        control_step = segment.control_sequence[current_index : current_index + 1].astype(np.float32)
        nominal_current_state = clamp_negative_vx_for_inference(nominal_rollout[current_index])

        nominal_step = compute_nominal_rollout(
            dynamics,
            nominal_current_state,
            control_step,
            fixed_dt,
            device,
        )
        nominal_rollout[current_index + 1] = nominal_step[-1]

        history_start = current_index - HISTORY_FRAME_COUNT
        history_states = clamp_negative_vx_for_inference(corrected_rollout[history_start:current_index])
        history_controls = segment.control_sequence[history_start:current_index].astype(np.float32)
        current_state = clamp_negative_vx_for_inference(corrected_rollout[current_index])
        branch_raw = build_branch_window_features(history_states, history_controls, current_state, control_step[0])
        trunk_raw = build_trunk_window_features(float(fixed_dt[0]))
        branch_input = normalize_feature_windows(branch_raw[None, ...], branch_context)
        trunk_input = normalize_feature_windows(trunk_raw[None, ...], trunk_context)

        with torch.no_grad():
            raw_force_residual = model(
                torch.as_tensor(branch_input, dtype=torch.float32, device=device),
                torch.as_tensor(trunk_input, dtype=torch.float32, device=device),
            )
            current_state_tensor = torch.as_tensor(current_state.reshape(1, -1), dtype=torch.float32, device=device)
            control_tensor = torch.as_tensor(control_step.reshape(1, 1, len(CONTROL_NAMES)), dtype=torch.float32, device=device)
            residual_gate = compute_residual_gate(current_state_tensor, control_tensor[:, 0], train_config)
            force_residual = apply_residual_gate(raw_force_residual, residual_gate)
            rollout, _, _ = rollout_one_step_with_time_query_forces(
                dynamics,
                current_state_tensor,
                control_tensor,
                torch.as_tensor(fixed_dt.reshape(1, 1), dtype=torch.float32, device=device),
                force_residual,
                torch.ones((1, 1), dtype=torch.bool, device=device),
            )

        corrected_rollout[current_index + 1] = rollout[0, -1].detach().cpu().numpy().astype(np.float32)

    return nominal_rollout, corrected_rollout


def compute_state_error_series(predicted_states: np.ndarray, reference_states: np.ndarray, state_name: str) -> np.ndarray:
    index = STATE_NAMES.index(state_name)
    if state_name == "yaw":
        return np.rad2deg(wrap_angle_error_np(predicted_states[:, index] - reference_states[:, index]))
    if state_name == "r":
        return np.rad2deg(predicted_states[:, index] - reference_states[:, index])
    return predicted_states[:, index] - reference_states[:, index]


def export_open_loop_csv(
    output_path: Path,
    segment: SegmentData,
    nominal_rollout: np.ndarray,
    corrected_rollout: np.ndarray,
) -> None:
    rows: dict[str, np.ndarray] = {"time_s": segment.time.astype(np.float32)}
    for index, name in enumerate(STATE_NAMES):
        rows[f"real_{name}"] = segment.real_rollout[:, index].astype(np.float32)
        rows[f"nominal_{name}"] = nominal_rollout[:, index].astype(np.float32)
        rows[f"deeponet_{name}"] = corrected_rollout[:, index].astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")


def plot_open_loop_trajectory(
    output_path: Path,
    segment: SegmentData,
    nominal_rollout: np.ndarray,
    corrected_rollout: np.ndarray,
) -> None:
    fig, axis = plt.subplots(figsize=(8, 7))
    axis.plot(segment.real_rollout[:, 0], segment.real_rollout[:, 1], label="Real", linewidth=2.0)
    axis.plot(nominal_rollout[:, 0], nominal_rollout[:, 1], label="Nominal", linewidth=1.5)
    axis.plot(corrected_rollout[:, 0], corrected_rollout[:, 1], label="PI-DeepONet", linewidth=1.8)
    axis.set_title("No-trailer Truck Open-loop Trajectory")
    axis.set_xlabel("X (m)")
    axis.set_ylabel("Y (m)")
    axis.grid(True, linestyle="--", alpha=0.35)
    axis.legend(loc="best")
    axis.set_aspect("equal", adjustable="box")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_open_loop_state_errors(
    output_path: Path,
    segment: SegmentData,
    nominal_rollout: np.ndarray,
    corrected_rollout: np.ndarray,
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
    for axis, name in zip(axes.ravel(), STATE_NAMES, strict=False):
        axis.plot(segment.time, compute_state_error_series(nominal_rollout, segment.real_rollout, name), label="Nominal", linewidth=1.2)
        axis.plot(segment.time, compute_state_error_series(corrected_rollout, segment.real_rollout, name), label="PI-DeepONet", linewidth=1.6)
        axis.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
        axis.set_title(f"{name} error")
        axis.set_ylabel(STATE_LABELS[name])
        axis.grid(True, linestyle="--", alpha=0.35)
    axes[-1, 0].set_xlabel("Time (s)")
    axes[-1, 1].set_xlabel("Time (s)")
    axes[0, 0].legend(loc="best")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def export_rmse_text(
    output_path: Path,
    segment: SegmentData,
    corrected_rollout: np.ndarray,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Segment: {segment.segment_name}\n")
        handle.write(f"CSV: {segment.csv_path}\n\n")
        handle.write("PI-DeepONet open-loop RMSE:\n")
        for name in STATE_NAMES:
            error = compute_state_error_series(corrected_rollout, segment.real_rollout, name)
            handle.write(f"  {name:<4} = {float(np.sqrt(np.mean(error ** 2))):.6f}\n")


def group_segments_by_condition(segments: list[SegmentData]) -> dict[str, list[SegmentData]]:
    groups: dict[str, list[SegmentData]] = {}
    for segment in segments:
        groups.setdefault(normalize_condition_name(getattr(segment, "condition", "unknown")), []).append(segment)
    return groups


def ordered_condition_names(groups: dict[str, list[SegmentData] | list[float]]) -> list[str]:
    known = [condition for condition in CONDITION_NAMES if condition in groups]
    extra = sorted(condition for condition in groups if condition not in CONDITION_TO_ID)
    return known + extra


def select_open_loop_validation_segments(val_segments: list[SegmentData], max_segments: int) -> list[SegmentData]:
    if max_segments <= 0:
        return list(val_segments)
    groups = group_segments_by_condition(val_segments)
    selected: list[SegmentData] = []
    for condition in ordered_condition_names(groups):
        condition_segments = groups[condition]
        if len(condition_segments) <= max_segments:
            selected.extend(condition_segments)
            continue
        indices = sorted(set(np.linspace(0, len(condition_segments) - 1, int(max_segments)).round().astype(int).tolist()))
        selected.extend(condition_segments[index] for index in indices)
    return selected


def compute_open_loop_validation_metrics(
    dynamics: NominalTruckDynamics,
    model: PhysicsInformedDeepONet,
    segments: list[SegmentData],
    branch_context: dict[str, np.ndarray],
    trunk_context: dict[str, np.ndarray],
    loss_context: dict[str, torch.Tensor],
    train_config: dict[str, float],
    device: torch.device,
) -> dict[str, float]:
    if not segments:
        return {"open_loop_score": float("nan")}

    payload = {
        "branch_context": branch_context,
        "trunk_context": trunk_context,
        "train_config": train_config,
        "fixed_dt_s": float(train_config.get("fixed_dt_s", FIXED_TIME_STEP_S)),
    }
    state_scale = loss_context["state_scale"].detach().cpu().numpy().reshape(-1).astype(np.float64)
    channel_weight = loss_context["channel_weight"].detach().cpu().numpy().reshape(-1).astype(np.float64)
    score_sum = 0.0
    score_count = 0
    condition_score_sum: dict[str, float] = {}
    condition_score_count: dict[str, int] = {}
    state_sq_sum = np.zeros((len(STATE_NAMES),), dtype=np.float64)
    state_count = 0

    was_training = model.training
    model.eval()
    with torch.no_grad():
        for segment in segments:
            _, corrected_rollout = evaluate_open_loop_on_segment(dynamics, model, payload, segment, device)
            state_error = corrected_rollout.astype(np.float64) - segment.real_rollout.astype(np.float64)
            state_error[:, 2] = wrap_angle_error_np(state_error[:, 2].astype(np.float32)).astype(np.float64)
            warmup_state_count = HISTORY_FRAME_COUNT + 1
            eval_error = state_error[warmup_state_count:]
            if eval_error.size == 0:
                continue
            weighted_error = (eval_error / np.maximum(state_scale.reshape(1, -1), 1.0e-8)) * channel_weight.reshape(1, -1)
            segment_score_sum = float(np.sum(weighted_error * weighted_error))
            segment_score_count = int(eval_error.shape[0])
            score_sum += segment_score_sum
            score_count += segment_score_count
            condition = normalize_condition_name(getattr(segment, "condition", "unknown"))
            condition_score_sum[condition] = condition_score_sum.get(condition, 0.0) + segment_score_sum
            condition_score_count[condition] = condition_score_count.get(condition, 0) + segment_score_count
            state_sq_sum += np.sum(eval_error * eval_error, axis=0)
            state_count += int(eval_error.shape[0])
    model.train(was_training)

    if score_count <= 0 or state_count <= 0:
        return {"open_loop_score": float("nan")}
    micro_score = score_sum / score_count
    condition_scores = {
        condition: condition_score_sum[condition] / float(condition_score_count[condition])
        for condition in condition_score_sum
        if condition_score_count.get(condition, 0) > 0
    }
    macro_score = float(np.mean(list(condition_scores.values()))) if condition_scores else float("nan")
    selection_mode = str(train_config.get("open_loop_selection_mode", "macro")).lower()
    if selection_mode not in {"macro", "micro"}:
        raise ValueError(f"Unsupported open_loop_selection_mode={selection_mode!r}. Supported values: macro, micro.")
    metrics = {
        "open_loop_score": macro_score if selection_mode == "macro" else micro_score,
        "open_loop_macro_score": macro_score,
        "open_loop_micro_score": micro_score,
    }
    for condition in ordered_condition_names({condition: [score] for condition, score in condition_scores.items()}):
        metrics[f"open_loop_{condition}_score"] = float(condition_scores[condition])
    rmse_values = np.sqrt(np.maximum(state_sq_sum / float(state_count), 0.0))
    for name, value in zip(STATE_NAMES, rmse_values, strict=False):
        metrics[f"open_loop_{name}_rmse"] = float(value)
    return metrics


def train_model(
    train_segments: list[SegmentData],
    val_segments: list[SegmentData],
    *,
    output_dir: Path,
    checkpoint_path: Path,
    latest_checkpoint_path: Path | None = None,
    resume_checkpoint_path: Path | None = None,
    warm_start_checkpoint_path: Path | None = None,
    train_config: dict[str, float] | None = None,
    model_config: dict[str, object] | None = None,
    device: torch.device | None = None,
) -> dict[str, object]:
    train_config = dict(DEFAULT_TRAIN_CONFIG if train_config is None else {**DEFAULT_TRAIN_CONFIG, **train_config})
    model_config = dict(DEFAULT_MODEL_CONFIG if model_config is None else model_config)
    checkpoint_path = Path(checkpoint_path)
    latest_checkpoint_path = default_latest_checkpoint_path(checkpoint_path) if latest_checkpoint_path is None else Path(latest_checkpoint_path)
    resume_checkpoint_path = None if resume_checkpoint_path is None else Path(resume_checkpoint_path)
    warm_start_checkpoint_path = None if warm_start_checkpoint_path is None else Path(warm_start_checkpoint_path)
    if resume_checkpoint_path is not None and warm_start_checkpoint_path is not None:
        raise ValueError("Use either resume_checkpoint_path or warm_start_checkpoint_path, not both.")

    seed = int(train_config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else device

    resume_payload: dict[str, object] | None = None
    warm_start_payload: dict[str, object] | None = None
    if resume_checkpoint_path is not None:
        if not resume_checkpoint_path.exists():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_checkpoint_path}")
        resume_payload = torch.load(resume_checkpoint_path, map_location=device, weights_only=False)
        validate_checkpoint_feature_layout(resume_payload)
        model_config = dict(resume_payload.get("model_config", model_config))
        checkpoint_train_config = dict(resume_payload.get("train_config", {}))
        for key in ("window_size", "window_stride", "fixed_dt_s"):
            if key in checkpoint_train_config:
                train_config[key] = checkpoint_train_config[key]
    if warm_start_checkpoint_path is not None:
        if not warm_start_checkpoint_path.exists():
            raise FileNotFoundError(f"Warm-start checkpoint does not exist: {warm_start_checkpoint_path}")
        warm_start_payload = torch.load(warm_start_checkpoint_path, map_location=device, weights_only=False)
        validate_checkpoint_feature_layout(warm_start_payload)
        model_config = dict(warm_start_payload.get("model_config", model_config))
        checkpoint_train_config = dict(warm_start_payload.get("train_config", {}))
        for key in ("window_size", "window_stride"):
            if key in checkpoint_train_config:
                train_config[key] = checkpoint_train_config[key]

    dynamics = NominalTruckDynamics(TRUCK_PARAMS).to(device)
    dynamics.eval()

    train_windows = build_window_dataset(
        dynamics,
        train_segments,
        window_size=int(train_config["window_size"]),
        stride=int(train_config["window_stride"]),
        fixed_dt_s=float(train_config["fixed_dt_s"]),
        device=device,
    )
    val_windows = build_window_dataset(
        dynamics,
        val_segments,
        window_size=int(train_config["window_size"]),
        stride=int(train_config["window_stride"]),
        fixed_dt_s=float(train_config["fixed_dt_s"]),
        device=device,
    )

    branch_context = compute_feature_context(train_windows.branch_raw, train_windows.transition_mask)
    trunk_context = compute_feature_context(train_windows.trunk_raw, train_windows.transition_mask)
    loss_context = build_loss_context(
        train_windows.nominal_error,
        train_windows.true_derivative,
        train_windows.state_mask,
        train_windows.transition_mask,
        device,
    )
    train_loader, val_loader = build_dataloaders(
        train_windows,
        val_windows,
        train_config,
        branch_context,
        trunk_context,
        device,
    )

    model = build_model(int(train_config["window_size"]), model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    target_epochs = int(train_config["epochs"])
    scheduler = build_lr_scheduler(optimizer, train_config, target_epochs)

    history: dict[str, list[float]] = {
        "train_total": [],
        "val_total": [],
        "train_state": [],
        "val_state": [],
        "train_dense_state": [],
        "val_dense_state": [],
        "train_derivative": [],
        "val_derivative": [],
        "train_force_reg": [],
        "val_force_reg": [],
        "train_force_smooth": [],
        "val_force_smooth": [],
        "train_quiet_vyr_constraint": [],
        "val_quiet_vyr_constraint": [],
        "train_quiet_force_constraint": [],
        "val_quiet_force_constraint": [],
        "train_force_reg_fx": [],
        "train_force_reg_fy": [],
        "train_force_reg_mz": [],
        "val_force_reg_fx": [],
        "val_force_reg_fy": [],
        "val_force_reg_mz": [],
        "train_force_smooth_fx": [],
        "train_force_smooth_fy": [],
        "train_force_smooth_mz": [],
        "val_force_smooth_fx": [],
        "val_force_smooth_fy": [],
        "val_force_smooth_mz": [],
        "train_grad_norm": [],
        "val_open_loop_score": [],
        "val_open_loop_macro_score": [],
        "val_open_loop_micro_score": [],
        "selection_score": [],
        "learning_rate": [],
        "train_residual_gate_mean": [],
        "val_residual_gate_mean": [],
        "train_quiet_lateral_mean": [],
        "val_quiet_lateral_mean": [],
        "optimizer_step": [],
    }
    for condition in CONDITION_NAMES:
        history[f"val_open_loop_{condition}_score"] = []
    for name in STATE_NAMES:
        history[f"train_{name}_rmse"] = []
        history[f"val_{name}_rmse"] = []
        history[f"val_open_loop_{name}_rmse"] = []

    best_val_loss = float("inf")
    best_selection_score = float("inf")
    best_open_loop_score = float("nan")
    best_epoch = 0
    best_state_dict: dict[str, torch.Tensor] | None = None
    start_epoch = 0
    completed_optimizer_steps = 0

    if warm_start_payload is not None:
        migrated_warm_start = load_model_state_dict_compatible(model, warm_start_payload["state_dict"])
        best_state_dict = None
        best_val_loss = float("inf")
        print(
            f"[warm-start] loaded model weights from {warm_start_checkpoint_path}; "
            "starting from epoch 0 with fresh optimizer/history."
        )
        if migrated_warm_start:
            print("[warm-start] migrated legacy shared force_head weights into split Fx/Fy/Mz heads.")
    elif resume_payload is not None:
        migrated_resume = load_model_state_dict_compatible(model, resume_payload["state_dict"])
        optimizer_state = resume_payload.get("optimizer_state_dict")
        if optimizer_state is not None and not migrated_resume:
            optimizer.load_state_dict(optimizer_state)
        elif optimizer_state is not None and migrated_resume:
            print("[resume] skipped optimizer state because legacy force_head was migrated to split Fx/Fy/Mz heads.")
        else:
            print(f"[resume] optimizer state not found in {resume_checkpoint_path}; continuing with a fresh optimizer.")

        saved_history = resume_payload.get("history")
        if isinstance(saved_history, dict):
            for key in history:
                if key in saved_history:
                    history[key] = [float(value) for value in saved_history[key]]
            pad_history_lengths(history)

        best_val_loss = float(resume_payload.get("best_val_loss", best_val_loss))
        best_selection_score = float(resume_payload.get("best_selection_score", best_val_loss))
        best_open_loop_score = float(resume_payload.get("best_open_loop_score", best_open_loop_score))
        saved_best_state = resume_payload.get("best_state_dict")
        if isinstance(saved_best_state, dict):
            best_state_dict, _ = migrate_force_head_state_dict(saved_best_state)
        elif np.isfinite(best_val_loss):
            best_state_dict = clone_state_dict(model)

        start_epoch = int(resume_payload.get("current_epoch", len(history["train_total"])))
        if "completed_optimizer_steps" in resume_payload:
            completed_optimizer_steps = int(resume_payload.get("completed_optimizer_steps", 0))
        elif history.get("optimizer_step"):
            completed_optimizer_steps = int(float(history["optimizer_step"][-1]))
        else:
            completed_optimizer_steps = 0
        best_epoch = int(resume_payload.get("best_epoch", start_epoch if np.isfinite(best_selection_score) else 0))
        scheduler_state = resume_payload.get("scheduler_state_dict")
        if scheduler is not None and scheduler_state is not None:
            scheduler.load_state_dict(scheduler_state)
        elif scheduler is not None:
            print(f"[resume] scheduler state not found in {resume_checkpoint_path}; continuing with a fresh scheduler.")
        print(f"[resume] loaded {resume_checkpoint_path} at epoch {start_epoch}, best_val_loss={best_val_loss:.6f}")

    output_dir.mkdir(parents=True, exist_ok=True)
    history_csv = output_dir / "training_history.csv"
    history_png = output_dir / "training_history.png"
    history_log_png = output_dir / "training_history_log_loss.png"

    last_completed_epoch = start_epoch
    epochs_without_improvement = 0
    early_stopping_patience = int(train_config.get("early_stopping_patience", 0))
    early_stopping_min_delta = float(train_config.get("early_stopping_min_delta", 0.0))
    max_steps = int(train_config.get("max_steps", 0))
    target_loss = float(train_config.get("target_loss", 0.0))
    target_loss_metric = str(train_config.get("target_loss_metric", "val_total"))
    allowed_target_metrics = {"train_total", "val_total", "selection_score"}
    if target_loss_metric not in allowed_target_metrics:
        raise ValueError(f"Unsupported target_loss_metric={target_loss_metric!r}. Supported values: {sorted(allowed_target_metrics)}.")
    open_loop_val_interval = int(train_config.get("open_loop_val_interval", 0))
    open_loop_val_weight = float(train_config.get("open_loop_val_weight", 1.0))
    open_loop_selection_mode = str(train_config.get("open_loop_selection_mode", "macro")).lower()
    open_loop_val_segments = select_open_loop_validation_segments(
        val_segments,
        int(train_config.get("open_loop_val_max_segments", 0)),
    )
    open_loop_validation_enabled = open_loop_val_interval > 0 and len(open_loop_val_segments) > 0
    if open_loop_validation_enabled:
        condition_counts = group_segments_by_condition(open_loop_val_segments)
        condition_text = ", ".join(f"{condition}:{len(condition_counts[condition])}" for condition in ordered_condition_names(condition_counts))
        print(
            f"open-loop validation = every {open_loop_val_interval} epoch(s), "
            f"segments = {len(open_loop_val_segments)} ({condition_text}), "
            f"selection = {open_loop_selection_mode}, weight = {open_loop_val_weight:g}"
        )
    if max_steps > 0 or target_loss > 0.0:
        target_text = f", target {target_loss_metric}<={target_loss:g}" if target_loss > 0.0 else ""
        max_step_text = f"max_steps={max_steps}" if max_steps > 0 else "max_steps=disabled"
        print(f"step-stop = {max_step_text}{target_text}")
    for epoch in range(start_epoch + 1, target_epochs + 1):
        remaining_train_steps = max_steps - completed_optimizer_steps if max_steps > 0 else None
        if remaining_train_steps is not None and remaining_train_steps <= 0:
            print(f"[step-stop] reached max_steps={max_steps}.")
            break
        current_learning_rate = get_current_learning_rate(optimizer)
        train_metrics = run_epoch(
            model,
            dynamics,
            train_loader,
            device,
            loss_context,
            train_config,
            optimizer,
            max_train_steps=remaining_train_steps,
        )
        completed_optimizer_steps += int(train_metrics.get("optimizer_steps", 0.0))
        with torch.no_grad():
            val_metrics = run_epoch(model, dynamics, val_loader, device, loss_context, train_config, None)
        last_completed_epoch = epoch

        history["train_total"].append(train_metrics["total_loss"])
        history["val_total"].append(val_metrics["total_loss"])
        history["train_state"].append(train_metrics["state_loss"])
        history["val_state"].append(val_metrics["state_loss"])
        history["train_dense_state"].append(train_metrics["dense_state_loss"])
        history["val_dense_state"].append(val_metrics["dense_state_loss"])
        history["train_derivative"].append(train_metrics["derivative_loss"])
        history["val_derivative"].append(val_metrics["derivative_loss"])
        history["train_force_reg"].append(train_metrics["force_reg"])
        history["val_force_reg"].append(val_metrics["force_reg"])
        history["train_force_smooth"].append(train_metrics["force_smooth"])
        history["val_force_smooth"].append(val_metrics["force_smooth"])
        history["train_quiet_vyr_constraint"].append(train_metrics["quiet_vyr_constraint"])
        history["val_quiet_vyr_constraint"].append(val_metrics["quiet_vyr_constraint"])
        history["train_quiet_force_constraint"].append(train_metrics["quiet_force_constraint"])
        history["val_quiet_force_constraint"].append(val_metrics["quiet_force_constraint"])
        history["train_force_reg_fx"].append(train_metrics["force_reg_fx"])
        history["train_force_reg_fy"].append(train_metrics["force_reg_fy"])
        history["train_force_reg_mz"].append(train_metrics["force_reg_mz"])
        history["val_force_reg_fx"].append(val_metrics["force_reg_fx"])
        history["val_force_reg_fy"].append(val_metrics["force_reg_fy"])
        history["val_force_reg_mz"].append(val_metrics["force_reg_mz"])
        history["train_force_smooth_fx"].append(train_metrics["force_smooth_fx"])
        history["train_force_smooth_fy"].append(train_metrics["force_smooth_fy"])
        history["train_force_smooth_mz"].append(train_metrics["force_smooth_mz"])
        history["val_force_smooth_fx"].append(val_metrics["force_smooth_fx"])
        history["val_force_smooth_fy"].append(val_metrics["force_smooth_fy"])
        history["val_force_smooth_mz"].append(val_metrics["force_smooth_mz"])
        history["train_grad_norm"].append(train_metrics["grad_norm"])
        history["learning_rate"].append(current_learning_rate)
        history["train_residual_gate_mean"].append(train_metrics["residual_gate_mean"])
        history["val_residual_gate_mean"].append(val_metrics["residual_gate_mean"])
        history["train_quiet_lateral_mean"].append(train_metrics["quiet_lateral_mean"])
        history["val_quiet_lateral_mean"].append(val_metrics["quiet_lateral_mean"])
        history["optimizer_step"].append(float(completed_optimizer_steps))
        for name in STATE_NAMES:
            history[f"train_{name}_rmse"].append(train_metrics[f"{name}_rmse"])
            history[f"val_{name}_rmse"].append(val_metrics[f"{name}_rmse"])

        open_loop_metrics: dict[str, float] = {"open_loop_score": float("nan")}
        should_run_open_loop = open_loop_validation_enabled and (
            epoch == start_epoch + 1 or epoch % open_loop_val_interval == 0 or epoch == target_epochs
        )
        if should_run_open_loop:
            open_loop_metrics = compute_open_loop_validation_metrics(
                dynamics,
                model,
                open_loop_val_segments,
                branch_context,
                trunk_context,
                loss_context,
                train_config,
                device,
            )
        open_loop_score = float(open_loop_metrics.get("open_loop_score", float("nan")))
        if open_loop_validation_enabled:
            selection_score = (
                float(val_metrics["total_loss"]) + open_loop_val_weight * open_loop_score
                if np.isfinite(open_loop_score)
                else float("nan")
            )
        else:
            selection_score = float(val_metrics["total_loss"])
        history["val_open_loop_score"].append(open_loop_score)
        history["val_open_loop_macro_score"].append(float(open_loop_metrics.get("open_loop_macro_score", float("nan"))))
        history["val_open_loop_micro_score"].append(float(open_loop_metrics.get("open_loop_micro_score", float("nan"))))
        for condition in CONDITION_NAMES:
            history[f"val_open_loop_{condition}_score"].append(
                float(open_loop_metrics.get(f"open_loop_{condition}_score", float("nan")))
            )
        history["selection_score"].append(selection_score)
        for name in STATE_NAMES:
            history[f"val_open_loop_{name}_rmse"].append(float(open_loop_metrics.get(f"open_loop_{name}_rmse", float("nan"))))

        improved = np.isfinite(selection_score) and selection_score < best_selection_score - early_stopping_min_delta
        if improved:
            best_val_loss = float(val_metrics["total_loss"])
            best_selection_score = float(selection_score)
            best_open_loop_score = float(open_loop_score)
            best_epoch = int(epoch)
            best_state_dict = clone_state_dict(model)
            epochs_without_improvement = 0
            best_payload = build_checkpoint_payload(
                model,
                branch_context,
                trunk_context,
                loss_context,
                model_config,
                train_config,
                best_val_loss,
                best_selection_score=best_selection_score,
                best_open_loop_score=best_open_loop_score,
                best_epoch=best_epoch,
                current_epoch=epoch,
                completed_optimizer_steps=completed_optimizer_steps,
                history=history,
                best_state_dict=best_state_dict,
            )
            save_checkpoint_payload(best_payload, checkpoint_path)
        epochs_without_improvement = epoch - best_epoch if best_epoch > 0 else epochs_without_improvement + 1

        if scheduler is not None:
            scheduler.step()

        latest_payload = build_checkpoint_payload(
            model,
            branch_context,
            trunk_context,
            loss_context,
            model_config,
            train_config,
            best_val_loss,
            best_selection_score=best_selection_score,
            best_open_loop_score=best_open_loop_score,
            best_epoch=best_epoch,
            current_epoch=epoch,
            completed_optimizer_steps=completed_optimizer_steps,
            optimizer=optimizer,
            scheduler=scheduler,
            history=history,
            best_state_dict=best_state_dict,
        )
        save_checkpoint_payload(latest_payload, latest_checkpoint_path)
        save_training_history(history, history_csv)

        if epoch == 1 or epoch % 20 == 0 or epoch == target_epochs or should_run_open_loop:
            open_loop_macro_score = float(open_loop_metrics.get("open_loop_macro_score", float("nan")))
            open_loop_micro_score = float(open_loop_metrics.get("open_loop_micro_score", float("nan")))
            open_loop_text = (
                f" | open_loop_selected={open_loop_score:.6f}"
                f" | open_loop_macro={open_loop_macro_score:.6f}"
                f" | open_loop_micro={open_loop_micro_score:.6f}"
                f" | selection={selection_score:.6f}"
                if np.isfinite(selection_score)
                else ""
            )
            print(
                f"epoch {epoch:03d} | train_total={train_metrics['total_loss']:.6f} | "
                f"val_total={val_metrics['total_loss']:.6f} | "
                f"val_state={val_metrics['state_loss']:.6f} | "
                f"val_dense={val_metrics['dense_state_loss']:.6f} | "
                f"lr={current_learning_rate:.6e} | "
                f"grad_norm={train_metrics['grad_norm']:.4f} | "
                f"step={completed_optimizer_steps} | "
                f"gate={train_metrics['residual_gate_mean']:.3f} | "
                f"quiet={train_metrics['quiet_lateral_mean']:.3f} | "
                f"val_yaw_deg={np.rad2deg(val_metrics['yaw_rmse']):.4f} | "
                f"val_r_deg={np.rad2deg(val_metrics['r_rmse']):.4f}"
                f"{open_loop_text}"
            )

        target_metric_values = {
            "train_total": float(train_metrics["total_loss"]),
            "val_total": float(val_metrics["total_loss"]),
            "selection_score": float(selection_score),
        }
        target_value = target_metric_values[target_loss_metric]
        if target_loss > 0.0 and np.isfinite(target_value) and target_value <= target_loss:
            print(f"[target-stop] {target_loss_metric}={target_value:.6g} <= target_loss={target_loss:g}.")
            break
        if max_steps > 0 and completed_optimizer_steps >= max_steps:
            print(f"[step-stop] reached max_steps={max_steps}.")
            break

        if early_stopping_patience > 0 and epochs_without_improvement >= early_stopping_patience:
            print(
                f"[early-stop] no selection_score improvement for {epochs_without_improvement} epochs "
                f"(patience={early_stopping_patience}, min_delta={early_stopping_min_delta:g}); "
                f"best_selection_score={best_selection_score:.6f}, best_val_loss={best_val_loss:.6f}."
            )
            break

    if best_state_dict is None:
        raise RuntimeError("Training finished without a valid checkpoint.")

    load_model_state_dict_compatible(model, best_state_dict)
    payload = build_checkpoint_payload(
        model,
        branch_context,
        trunk_context,
        loss_context,
        model_config,
        train_config,
        best_val_loss,
        best_selection_score=best_selection_score,
        best_open_loop_score=best_open_loop_score,
        best_epoch=best_epoch,
        current_epoch=last_completed_epoch,
        completed_optimizer_steps=completed_optimizer_steps,
        history=history,
        best_state_dict=best_state_dict,
    )
    save_checkpoint_payload(payload, checkpoint_path)

    save_training_history(history, history_csv)
    plot_training_history(history, history_png)
    plot_log_loss_history(history, history_log_png)

    return {
        "checkpoint_path": checkpoint_path,
        "latest_checkpoint_path": latest_checkpoint_path,
        "history_csv": history_csv,
        "history_png": history_png,
        "history_log_png": history_log_png,
        "best_val_loss": best_val_loss,
        "best_selection_score": best_selection_score,
        "best_open_loop_score": best_open_loop_score,
        "best_epoch": best_epoch,
        "start_epoch": start_epoch,
        "completed_epoch": last_completed_epoch,
        "completed_optimizer_steps": completed_optimizer_steps,
        "payload": payload,
    }
