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

from .config import CONTROL_NAMES, STATE_LABELS, STATE_NAMES
from .data import SegmentData
from .dynamics import NominalTruckDynamics, wrap_angle_error_np, wrap_angle_error_torch
from .point_residual_config import (
    DEFAULT_POINT_RESIDUAL_MODEL_CONFIG,
    DEFAULT_POINT_RESIDUAL_TRAIN_CONFIG,
    POINT_FORCE_RESIDUAL_NAMES,
    POINT_INTEGRATION_QUERY_TAU,
    POINT_TRUNK_FEATURE_NAMES,
    POINT_VELOCITY_LOSS_WEIGHTS,
    POINT_VELOCITY_STATE_NAMES,
    TRUCK_PARAMS,
    build_point_branch_feature_names,
)
from .point_residual_model import PointResidualOperator
from .point_residual_rollout import (
    build_interval_query_time_features_np,
    build_point_branch_features_np,
    np_context_to_torch,
    rollout_interpolated_nominal_control,
    rollout_point_residual_operator_dense_supervision,
    rollout_point_residual_operator,
)


@dataclass
class PointResidualWindowDatasetArrays:
    initial_state: np.ndarray
    control_seq: np.ndarray
    control_next_seq: np.ndarray
    dt_seq: np.ndarray
    interval_control_point_seq: np.ndarray
    dense_dt_seq: np.ndarray
    dense_true_states: np.ndarray
    dense_state_mask: np.ndarray
    true_rollout: np.ndarray
    state_mask: np.ndarray
    transition_mask: np.ndarray
    branch_raw: np.ndarray
    trunk_raw: np.ndarray


@dataclass
class PointResidualInferenceResults:
    nominal_open_rollout: np.ndarray
    corrected_open_rollout: np.ndarray
    nominal_single_step_rollout: np.ndarray
    corrected_single_step_rollout: np.ndarray
    open_loop_force_query_rollout: np.ndarray
    single_step_force_query_rollout: np.ndarray


def clone_state_dict(model: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def validate_integration_query_tau(query_tau: list[float] | np.ndarray) -> np.ndarray:
    query_tau_np = np.asarray(query_tau, dtype=np.float32).reshape(-1)
    expected = np.asarray(POINT_INTEGRATION_QUERY_TAU, dtype=np.float32)
    if query_tau_np.shape != expected.shape or not np.allclose(query_tau_np, expected, atol=1.0e-6):
        raise ValueError(
            "Point residual rollout currently expects RK4 query tau values "
            f"{expected.tolist()}, got {query_tau_np.tolist()}."
        )
    return query_tau_np


def build_window_starts(total_transitions: int, window_size: int, stride: int) -> list[int]:
    if total_transitions <= window_size:
        return [0]
    starts = list(range(0, max(total_transitions - window_size + 1, 1), max(stride, 1)))
    last_start = total_transitions - window_size
    if starts[-1] != last_start:
        starts.append(last_start)
    return starts


def resolve_next_controls(control_sequence: np.ndarray) -> np.ndarray:
    if control_sequence.ndim != 2:
        raise ValueError(f"Expected control_sequence shape [T, C], got {control_sequence.shape}")
    transition_count = int(control_sequence.shape[0])
    if transition_count <= 0:
        return control_sequence.copy()

    next_controls = np.empty_like(control_sequence)
    next_controls[:-1] = control_sequence[1:]
    next_controls[-1] = control_sequence[-1]
    return next_controls.astype(np.float32)


def sample_random_state_index_path(
    start_index: int,
    max_control_index: int,
    window_size: int,
    max_row_gap: int,
    rng: np.random.Generator,
) -> list[int]:
    if start_index < 0 or start_index > max_control_index:
        return []

    state_indices = [int(start_index)]
    current_index = int(start_index)
    safe_max_gap = max(int(max_row_gap), 1)

    for _ in range(int(window_size)):
        lower = current_index + 1
        upper = min(current_index + safe_max_gap, max_control_index)
        if lower > upper:
            break
        next_index = int(rng.integers(lower, upper + 1))
        state_indices.append(next_index)
        current_index = next_index

    return state_indices


def build_point_window_dataset(
    segments: list[SegmentData],
    *,
    window_size: int,
    stride: int,
    query_tau: list[float] | np.ndarray,
    max_row_gap: int,
    rng: np.random.Generator,
) -> PointResidualWindowDatasetArrays:
    query_tau_np = validate_integration_query_tau(query_tau)
    branch_feature_names = build_point_branch_feature_names(max_row_gap)
    branch_list: list[np.ndarray] = []
    trunk_list: list[np.ndarray] = []
    initial_state_list: list[np.ndarray] = []
    control_list: list[np.ndarray] = []
    control_next_list: list[np.ndarray] = []
    dt_list: list[np.ndarray] = []
    interval_control_point_list: list[np.ndarray] = []
    dense_dt_list: list[np.ndarray] = []
    dense_true_state_list: list[np.ndarray] = []
    dense_state_mask_list: list[np.ndarray] = []
    true_rollout_list: list[np.ndarray] = []
    state_mask_list: list[np.ndarray] = []
    transition_mask_list: list[np.ndarray] = []

    for segment in segments:
        total_transitions = int(segment.control_sequence.shape[0])
        if total_transitions < 2:
            continue
        for start in build_window_starts(total_transitions, window_size, stride):
            sampled_state_indices = sample_random_state_index_path(
                start,
                total_transitions - 1,
                window_size,
                max_row_gap,
                rng,
            )
            if len(sampled_state_indices) < 2:
                continue

            current_indices = np.asarray(sampled_state_indices[:-1], dtype=np.int64)
            next_indices = np.asarray(sampled_state_indices[1:], dtype=np.int64)
            valid_transitions = int(current_indices.shape[0])
            valid_states = valid_transitions + 1

            true_rollout_valid = segment.real_rollout[np.asarray(sampled_state_indices, dtype=np.int64)].astype(np.float32)
            control_valid = segment.control_sequence[current_indices].astype(np.float32)
            control_next_valid = segment.control_sequence[next_indices].astype(np.float32)
            dense_dt_valid_list: list[np.ndarray] = []
            dense_true_state_valid_list: list[np.ndarray] = []
            dense_control_point_valid_list: list[np.ndarray] = []
            for current_index, next_index in zip(current_indices.tolist(), next_indices.tolist(), strict=False):
                # Preserve every original sample between i and j so the interval
                # contributes dense supervision instead of only an endpoint loss.
                dense_dt_values = segment.dt_values[current_index:next_index].astype(np.float32)
                dense_true_states = segment.real_rollout[current_index + 1 : next_index + 1].astype(np.float32)
                dense_control_points = segment.control_sequence[current_index : next_index + 1].astype(np.float32)
                dense_dt_valid_list.append(dense_dt_values)
                dense_true_state_valid_list.append(dense_true_states)
                dense_control_point_valid_list.append(dense_control_points)

            dt_valid = np.asarray(
                [float(np.sum(dense_dt_values, dtype=np.float32)) for dense_dt_values in dense_dt_valid_list],
                dtype=np.float32,
            )

            true_rollout_window = np.repeat(true_rollout_valid[-1:], window_size + 1, axis=0)
            true_rollout_window[:valid_states] = true_rollout_valid

            control_window = np.repeat(control_valid[-1:], window_size, axis=0)
            control_window[:valid_transitions] = control_valid
            control_next_window = np.repeat(control_next_valid[-1:], window_size, axis=0)
            control_next_window[:valid_transitions] = control_next_valid

            dt_default = float(np.median(dt_valid)) if dt_valid.size > 0 else 0.02
            dt_window = np.full((window_size,), dt_default, dtype=np.float32)
            dt_window[:valid_transitions] = dt_valid
            interval_control_point_window = np.zeros((window_size, max_row_gap + 1, len(CONTROL_NAMES)), dtype=np.float32)
            dense_dt_window = np.zeros((window_size, max_row_gap), dtype=np.float32)
            dense_true_state_window = np.zeros((window_size, max_row_gap, len(STATE_NAMES)), dtype=np.float32)
            dense_state_mask = np.zeros((window_size, max_row_gap), dtype=np.bool_)

            state_mask = np.zeros((window_size + 1,), dtype=np.bool_)
            transition_mask = np.zeros((window_size,), dtype=np.bool_)
            state_mask[:valid_states] = True
            transition_mask[:valid_transitions] = True

            branch_raw = np.zeros((window_size, len(branch_feature_names)), dtype=np.float32)
            trunk_raw = np.zeros((window_size, max_row_gap, len(query_tau_np), len(POINT_TRUNK_FEATURE_NAMES)), dtype=np.float32)
            if valid_transitions > 0:
                for transition_index, (dense_dt_values, dense_true_states, dense_control_points) in enumerate(
                    zip(dense_dt_valid_list, dense_true_state_valid_list, dense_control_point_valid_list, strict=False)
                ):
                    valid_substeps = int(dense_dt_values.shape[0])
                    valid_control_nodes = int(dense_control_points.shape[0])
                    interval_control_point_window[transition_index] = dense_control_points[-1]
                    interval_control_point_window[transition_index, :valid_control_nodes] = dense_control_points
                    dense_dt_window[transition_index, :valid_substeps] = dense_dt_values
                    dense_true_state_window[transition_index, :valid_substeps] = dense_true_states
                    dense_state_mask[transition_index, :valid_substeps] = True
                    trunk_raw[transition_index, :valid_substeps] = build_interval_query_time_features_np(
                        dense_dt_values,
                        query_tau_np,
                    )
                branch_raw[:valid_transitions] = build_point_branch_features_np(
                    true_rollout_valid[:-1],
                    interval_control_point_window[:valid_transitions],
                    dense_dt_window[:valid_transitions],
                )

            branch_list.append(branch_raw)
            trunk_list.append(trunk_raw)
            initial_state_list.append(true_rollout_valid[0].copy())
            control_list.append(control_window)
            control_next_list.append(control_next_window)
            dt_list.append(dt_window)
            interval_control_point_list.append(interval_control_point_window)
            dense_dt_list.append(dense_dt_window)
            dense_true_state_list.append(dense_true_state_window)
            dense_state_mask_list.append(dense_state_mask)
            true_rollout_list.append(true_rollout_window)
            state_mask_list.append(state_mask)
            transition_mask_list.append(transition_mask)

    if not branch_list:
        raise RuntimeError("No point-residual windows were produced from the given segments.")

    return PointResidualWindowDatasetArrays(
        initial_state=np.asarray(initial_state_list, dtype=np.float32),
        control_seq=np.asarray(control_list, dtype=np.float32),
        control_next_seq=np.asarray(control_next_list, dtype=np.float32),
        dt_seq=np.asarray(dt_list, dtype=np.float32),
        interval_control_point_seq=np.asarray(interval_control_point_list, dtype=np.float32),
        dense_dt_seq=np.asarray(dense_dt_list, dtype=np.float32),
        dense_true_states=np.asarray(dense_true_state_list, dtype=np.float32),
        dense_state_mask=np.asarray(dense_state_mask_list, dtype=np.bool_),
        true_rollout=np.asarray(true_rollout_list, dtype=np.float32),
        state_mask=np.asarray(state_mask_list, dtype=np.bool_),
        transition_mask=np.asarray(transition_mask_list, dtype=np.bool_),
        branch_raw=np.asarray(branch_list, dtype=np.float32),
        trunk_raw=np.asarray(trunk_list, dtype=np.float32),
    )


def compute_branch_feature_context(raw_windows: np.ndarray, transition_mask: np.ndarray) -> dict[str, np.ndarray]:
    valid_samples = raw_windows[transition_mask]
    if valid_samples.size == 0:
        valid_samples = raw_windows.reshape(-1, raw_windows.shape[-1])
    feature_mean = valid_samples.mean(axis=0).astype(np.float32)
    feature_std = valid_samples.std(axis=0).astype(np.float32)
    feature_scale = np.maximum(feature_std, 1.0e-3).astype(np.float32)
    return {
        "feature_mean": feature_mean,
        "feature_scale": feature_scale,
    }


def compute_trunk_feature_context(raw_queries: np.ndarray, dense_state_mask: np.ndarray) -> dict[str, np.ndarray]:
    valid_queries = raw_queries[dense_state_mask]
    if valid_queries.size == 0:
        valid_queries = raw_queries.reshape(-1, raw_queries.shape[-1])
    else:
        valid_queries = valid_queries.reshape(-1, raw_queries.shape[-1])
    feature_mean = valid_queries.mean(axis=0).astype(np.float32)
    feature_std = valid_queries.std(axis=0).astype(np.float32)
    feature_scale = np.maximum(feature_std, 1.0e-4).astype(np.float32)
    return {
        "feature_mean": feature_mean,
        "feature_scale": feature_scale,
    }


def build_velocity_loss_context(
    dense_true_states: np.ndarray,
    dense_state_mask: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    velocity_indices = [STATE_NAMES.index(name) for name in POINT_VELOCITY_STATE_NAMES]
    valid_velocity = dense_true_states[..., velocity_indices][dense_state_mask]
    if valid_velocity.size == 0:
        valid_velocity = dense_true_states[..., velocity_indices].reshape(-1, len(velocity_indices))

    velocity_scale = np.sqrt(np.mean(valid_velocity ** 2, axis=0)).astype(np.float32)
    velocity_scale = np.maximum(
        velocity_scale,
        np.array([0.2, 0.05, np.deg2rad(0.2)], dtype=np.float32),
    )
    channel_weight = np.array([POINT_VELOCITY_LOSS_WEIGHTS[name] for name in POINT_VELOCITY_STATE_NAMES], dtype=np.float32)
    return {
        "velocity_scale": torch.as_tensor(velocity_scale.reshape(1, 1, -1), dtype=torch.float32, device=device),
        "channel_weight": torch.as_tensor(channel_weight.reshape(1, 1, -1), dtype=torch.float32, device=device),
        "velocity_indices": torch.as_tensor(velocity_indices, dtype=torch.long, device=device),
    }


def masked_mean_square(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(dtype=values.dtype)
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    numerator = torch.sum(values.square() * weights)
    denominator = torch.clamp(torch.sum(weights), min=1.0)
    return numerator / denominator


def masked_mean(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(dtype=values.dtype)
    while weights.ndim < values.ndim:
        weights = weights.unsqueeze(-1)
    numerator = torch.sum(values * weights)
    denominator = torch.clamp(torch.sum(weights), min=1.0)
    return numerator / denominator


def compute_point_loss_components(
    predicted_dense_states: torch.Tensor,
    true_dense_states: torch.Tensor,
    dense_state_mask: torch.Tensor,
    dense_dt_sequence: torch.Tensor,
    force_query_rollout: torch.Tensor,
    force_scale: torch.Tensor,
    velocity_context: dict[str, torch.Tensor],
    train_config: dict[str, float],
    query_tau: torch.Tensor,
) -> dict[str, torch.Tensor]:
    velocity_indices = velocity_context["velocity_indices"]
    predicted_velocity = predicted_dense_states.index_select(dim=3, index=velocity_indices)
    true_velocity = true_dense_states.index_select(dim=3, index=velocity_indices)

    velocity_error = predicted_velocity - true_velocity
    weighted_velocity_error = (
        velocity_error / velocity_context["velocity_scale"]
    ) * velocity_context["channel_weight"]
    velocity_loss = masked_mean_square(weighted_velocity_error, dense_state_mask)

    safe_force_scale = torch.clamp(force_scale.view(1, 1, 1, 1, -1), min=1.0)
    scaled_force = force_query_rollout / safe_force_scale
    force_energy = torch.mean(scaled_force.square(), dim=(-1, -2))
    force_reg = masked_mean(force_energy, dense_state_mask)

    if force_query_rollout.shape[3] > 1:
        smooth_force = force_query_rollout[:, :, :, 1:] - force_query_rollout[:, :, :, :-1]
        query_tau_step = torch.clamp(torch.diff(query_tau).view(1, 1, 1, -1, 1), min=1.0e-4)
        normalized_smooth = smooth_force / query_tau_step
        smooth_energy = torch.mean((normalized_smooth / safe_force_scale).square(), dim=(-1, -2))
        force_smooth = masked_mean(smooth_energy, dense_state_mask)
    else:
        force_smooth = torch.zeros((), dtype=force_query_rollout.dtype, device=force_query_rollout.device)

    total_loss = (
        float(train_config["velocity_loss_weight"]) * velocity_loss
        + float(train_config["force_reg_weight"]) * force_reg
        + float(train_config["force_smooth_weight"]) * force_smooth
    )
    return {
        "total_loss": total_loss,
        "velocity_loss": velocity_loss,
        "force_reg": force_reg,
        "force_smooth": force_smooth,
    }


def run_point_epoch(
    model: PointResidualOperator,
    dynamics: NominalTruckDynamics,
    loader: DataLoader,
    device: torch.device,
    branch_context: dict[str, torch.Tensor],
    trunk_context: dict[str, torch.Tensor],
    velocity_context: dict[str, torch.Tensor],
    train_config: dict[str, float],
    query_tau: torch.Tensor,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float]:
    is_train = optimizer is not None
    model.train(mode=is_train)

    totals = {
        "total_loss": 0.0,
        "velocity_loss": 0.0,
        "force_reg": 0.0,
        "force_smooth": 0.0,
    }
    sample_count = 0
    state_sq_sum = torch.zeros(len(STATE_NAMES), dtype=torch.float32, device=device)
    state_count = torch.zeros(len(STATE_NAMES), dtype=torch.float32, device=device)

    for (
        initial_state_batch,
        interval_control_point_seq_batch,
        dense_dt_seq_batch,
        dense_true_states_batch,
        dense_state_mask_batch,
    ) in loader:
        initial_state_batch = initial_state_batch.to(device)
        interval_control_point_seq_batch = interval_control_point_seq_batch.to(device)
        dense_dt_seq_batch = dense_dt_seq_batch.to(device)
        dense_true_states_batch = dense_true_states_batch.to(device)
        dense_state_mask_batch = dense_state_mask_batch.to(device)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        dense_rollout_outputs = rollout_point_residual_operator_dense_supervision(
            dynamics,
            model,
            initial_state_batch,
            interval_control_point_seq_batch,
            dense_dt_seq_batch,
            dense_state_mask_batch,
            branch_context,
            trunk_context,
            query_tau,
        )
        predicted_dense_states = dense_rollout_outputs.dense_state_rollout
        loss_parts = compute_point_loss_components(
            predicted_dense_states,
            dense_true_states_batch,
            dense_state_mask_batch,
            dense_dt_seq_batch,
            dense_rollout_outputs.force_query_rollout,
            model.force_scale,
            velocity_context,
            train_config,
            query_tau,
        )

        if is_train:
            loss_parts["total_loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_config["gradient_clip_norm"]))
            optimizer.step()

        batch_size = int(initial_state_batch.shape[0])
        sample_count += batch_size
        for key in totals:
            totals[key] += float(loss_parts[key].item()) * batch_size

        state_error = predicted_dense_states - dense_true_states_batch
        state_error = state_error.clone()
        state_error[:, :, :, 2] = wrap_angle_error_torch(state_error[:, :, :, 2])
        state_error_sq = state_error.square() * dense_state_mask_batch.unsqueeze(-1).to(dtype=state_error.dtype)
        state_sq_sum += torch.sum(state_error_sq, dim=(0, 1, 2))
        state_count += torch.sum(dense_state_mask_batch.unsqueeze(-1).to(dtype=state_error.dtype), dim=(0, 1, 2))

    if sample_count <= 0:
        raise RuntimeError("Epoch saw zero samples.")

    rmse = torch.sqrt(torch.clamp(state_sq_sum / torch.clamp(state_count, min=1.0), min=0.0)).detach().cpu().numpy()
    metrics = {key: value / sample_count for key, value in totals.items()}
    for name, value in zip(STATE_NAMES, rmse, strict=False):
        metrics[f"{name}_rmse"] = float(value)
    return metrics


def build_dataloaders(
    train_windows: PointResidualWindowDatasetArrays,
    val_windows: PointResidualWindowDatasetArrays,
    train_config: dict[str, float],
    device: torch.device,
) -> tuple[DataLoader, DataLoader]:
    train_loader = build_point_window_loader(
        train_windows,
        batch_size=int(train_config["batch_size"]),
        device=device,
        shuffle=True,
    )
    val_loader = build_point_window_loader(
        val_windows,
        batch_size=int(train_config["batch_size"]),
        device=device,
        shuffle=False,
    )
    return train_loader, val_loader


def build_point_window_loader(
    windows: PointResidualWindowDatasetArrays,
    *,
    batch_size: int,
    device: torch.device,
    shuffle: bool,
) -> DataLoader:
    return DataLoader(
        TensorDataset(
            torch.as_tensor(windows.initial_state, dtype=torch.float32),
            torch.as_tensor(windows.interval_control_point_seq, dtype=torch.float32),
            torch.as_tensor(windows.dense_dt_seq, dtype=torch.float32),
            torch.as_tensor(windows.dense_true_states, dtype=torch.float32),
            torch.as_tensor(windows.dense_state_mask, dtype=torch.bool),
        ),
        batch_size=min(int(batch_size), windows.initial_state.shape[0]),
        shuffle=shuffle,
        num_workers=0,
        pin_memory=device.type == "cuda",
        drop_last=False,
    )


def build_point_residual_model(
    model_config: dict[str, object],
    *,
    branch_feature_names: list[str],
) -> PointResidualOperator:
    wheel_base = float(TRUCK_PARAMS["L_t"])
    force_scale = [
        0.30 * float(TRUCK_PARAMS["m_t"]) * 9.81,
        0.40 * float(TRUCK_PARAMS["m_t"]) * 9.81,
        0.25 * float(TRUCK_PARAMS["m_t"]) * 9.81 * wheel_base,
    ]
    return PointResidualOperator(
        branch_input_dim=len(branch_feature_names),
        trunk_input_dim=len(POINT_TRUNK_FEATURE_NAMES),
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
    axes[0].plot(history["train_velocity"], label="train_velocity", linewidth=1.2, linestyle="--")
    axes[0].plot(history["val_velocity"], label="val_velocity", linewidth=1.2, linestyle="--")
    if "learning_rate" in history:
        lr_axis = axes[0].twinx()
        lr_axis.plot(history["learning_rate"], label="learning_rate", linewidth=1.1, color="tab:green", alpha=0.7)
        lr_axis.set_ylabel("LR")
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


def save_training_history(history: dict[str, list[float]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(output_path, index=False, encoding="utf-8-sig")


def build_checkpoint_payload(
    model: PointResidualOperator,
    branch_context: dict[str, np.ndarray],
    trunk_context: dict[str, np.ndarray],
    velocity_context: dict[str, torch.Tensor],
    model_config: dict[str, object],
    train_config: dict[str, float],
    branch_feature_names: list[str],
    query_tau: np.ndarray,
    best_val_loss: float,
) -> dict[str, object]:
    return {
        "model_type": "point_residual_operator_no_trailer_truck",
        "operator_form": "interval_branch_time_query",
        "query_time_definition": "seconds from interval start",
        "query_tau": query_tau.astype(np.float32),
        "state_dict": model.state_dict(),
        "model_config": dict(model_config),
        "train_config": dict(train_config),
        "truck_params": dict(TRUCK_PARAMS),
        "branch_feature_names": list(branch_feature_names),
        "trunk_feature_names": list(POINT_TRUNK_FEATURE_NAMES),
        "force_residual_names": list(POINT_FORCE_RESIDUAL_NAMES),
        "branch_context": {key: value.astype(np.float32) for key, value in branch_context.items()},
        "trunk_context": {key: value.astype(np.float32) for key, value in trunk_context.items()},
        "velocity_context": {
            "velocity_scale": velocity_context["velocity_scale"].detach().cpu().numpy().reshape(-1).astype(np.float32),
            "channel_weight": velocity_context["channel_weight"].detach().cpu().numpy().reshape(-1).astype(np.float32),
            "velocity_indices": velocity_context["velocity_indices"].detach().cpu().numpy().reshape(-1).astype(np.int64),
        },
        "best_val_loss": float(best_val_loss),
    }


def validate_checkpoint_feature_layout(payload: dict[str, object]) -> None:
    checkpoint_branch_names = list(payload.get("branch_feature_names", []))
    checkpoint_trunk_names = list(payload.get("trunk_feature_names", []))
    expected_trunk_names = list(POINT_TRUNK_FEATURE_NAMES)
    expected_branch_names = list(
        build_point_branch_feature_names(int(payload.get("train_config", {}).get("max_row_gap", 1)))
    )
    if checkpoint_trunk_names != expected_trunk_names or checkpoint_branch_names != expected_branch_names:
        raise ValueError(
            "Checkpoint feature layout does not match the point residual operator architecture. "
            f"Expected branch={expected_branch_names}, trunk={expected_trunk_names}; "
            f"got branch={checkpoint_branch_names}, trunk={checkpoint_trunk_names}. "
            "Please retrain or use a checkpoint produced by the same point-residual feature definition."
        )
    validate_integration_query_tau(payload.get("query_tau", POINT_INTEGRATION_QUERY_TAU))


def load_point_residual_checkpoint(
    checkpoint_path: Path,
    device: torch.device,
) -> tuple[PointResidualOperator, dict[str, object]]:
    payload = torch.load(checkpoint_path, map_location=device, weights_only=False)
    validate_checkpoint_feature_layout(payload)
    model_config = payload["model_config"]
    model = build_point_residual_model(model_config, branch_feature_names=list(payload["branch_feature_names"]))
    model.load_state_dict(payload["state_dict"])
    model.to(device)
    model.eval()
    return model, payload


def build_point_residual_inference_results_on_segment(
    dynamics: NominalTruckDynamics,
    model: PointResidualOperator,
    payload: dict[str, object],
    segment: SegmentData,
    device: torch.device,
) -> PointResidualInferenceResults:
    branch_context = np_context_to_torch(payload["branch_context"], device)
    trunk_context = np_context_to_torch(payload["trunk_context"], device)
    query_tau = torch.as_tensor(validate_integration_query_tau(payload["query_tau"]), dtype=torch.float32, device=device)

    control_seq = segment.control_sequence.astype(np.float32)
    control_next_seq = resolve_next_controls(control_seq)
    dt_seq = segment.dt_values.astype(np.float32)
    transition_count = int(control_seq.shape[0])
    if transition_count <= 0:
        raise ValueError(f"Segment {segment.segment_name} does not contain any valid transitions.")

    initial_state_open_t = torch.as_tensor(segment.initial_state.reshape(1, -1), dtype=torch.float32, device=device)
    control_seq_open_t = torch.as_tensor(
        control_seq.reshape(1, transition_count, control_seq.shape[1]),
        dtype=torch.float32,
        device=device,
    )
    control_next_seq_open_t = torch.as_tensor(
        control_next_seq.reshape(1, transition_count, control_next_seq.shape[1]),
        dtype=torch.float32,
        device=device,
    )
    dt_seq_open_t = torch.as_tensor(dt_seq.reshape(1, transition_count), dtype=torch.float32, device=device)
    transition_mask_open_t = torch.ones((1, transition_count), dtype=torch.bool, device=device)

    initial_state_single_t = torch.as_tensor(segment.real_rollout[:-1], dtype=torch.float32, device=device)
    control_seq_single_t = torch.as_tensor(control_seq[:, None, :], dtype=torch.float32, device=device)
    control_next_seq_single_t = torch.as_tensor(control_next_seq[:, None, :], dtype=torch.float32, device=device)
    dt_seq_single_t = torch.as_tensor(dt_seq[:, None], dtype=torch.float32, device=device)
    transition_mask_single_t = torch.ones((transition_count, 1), dtype=torch.bool, device=device)

    with torch.no_grad():
        nominal_open_rollout_t, _ = rollout_interpolated_nominal_control(
            dynamics,
            initial_state_open_t,
            control_seq_open_t,
            control_next_seq_open_t,
            dt_seq_open_t,
            query_tau,
            transition_mask=transition_mask_open_t,
        )
        corrected_open_outputs = rollout_point_residual_operator(
            dynamics,
            model,
            initial_state_open_t,
            control_seq_open_t,
            control_next_seq_open_t,
            dt_seq_open_t,
            branch_context,
            trunk_context,
            query_tau,
            transition_mask=transition_mask_open_t,
        )

        nominal_single_rollout_t, _ = rollout_interpolated_nominal_control(
            dynamics,
            initial_state_single_t,
            control_seq_single_t,
            control_next_seq_single_t,
            dt_seq_single_t,
            query_tau,
            transition_mask=transition_mask_single_t,
        )
        corrected_single_outputs = rollout_point_residual_operator(
            dynamics,
            model,
            initial_state_single_t,
            control_seq_single_t,
            control_next_seq_single_t,
            dt_seq_single_t,
            branch_context,
            trunk_context,
            query_tau,
            transition_mask=transition_mask_single_t,
        )

    nominal_open_rollout = nominal_open_rollout_t[0].detach().cpu().numpy().astype(np.float32)
    corrected_open_rollout = corrected_open_outputs.state_rollout[0].detach().cpu().numpy().astype(np.float32)
    open_loop_force_query_rollout = corrected_open_outputs.force_query_rollout[0].detach().cpu().numpy().astype(np.float32)

    nominal_single_next = nominal_single_rollout_t[:, 1].detach().cpu().numpy().astype(np.float32)
    corrected_single_next = corrected_single_outputs.state_rollout[:, 1].detach().cpu().numpy().astype(np.float32)
    nominal_single_step_rollout = np.concatenate(
        [segment.real_rollout[:1].astype(np.float32), nominal_single_next],
        axis=0,
    )
    corrected_single_step_rollout = np.concatenate(
        [segment.real_rollout[:1].astype(np.float32), corrected_single_next],
        axis=0,
    )
    single_step_force_query_rollout = corrected_single_outputs.force_query_rollout[:, 0].detach().cpu().numpy().astype(np.float32)

    return PointResidualInferenceResults(
        nominal_open_rollout=nominal_open_rollout,
        corrected_open_rollout=corrected_open_rollout,
        nominal_single_step_rollout=nominal_single_step_rollout,
        corrected_single_step_rollout=corrected_single_step_rollout,
        open_loop_force_query_rollout=open_loop_force_query_rollout,
        single_step_force_query_rollout=single_step_force_query_rollout,
    )


def build_nominal_and_corrected_rollout_on_segment(
    dynamics: NominalTruckDynamics,
    model: PointResidualOperator,
    payload: dict[str, object],
    segment: SegmentData,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    results = build_point_residual_inference_results_on_segment(dynamics, model, payload, segment, device)
    return (
        results.nominal_open_rollout,
        results.corrected_open_rollout,
        results.open_loop_force_query_rollout,
    )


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
        rows[f"point_residual_{name}"] = corrected_rollout[:, index].astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")


def export_rollout_comparison_csv(
    output_path: Path,
    segment: SegmentData,
    results: PointResidualInferenceResults,
) -> None:
    rows: dict[str, np.ndarray] = {"time_s": segment.time.astype(np.float32)}
    rollout_map = {
        "real": segment.real_rollout,
        "base_open": results.nominal_open_rollout,
        "point_residual_open": results.corrected_open_rollout,
        "base_single": results.nominal_single_step_rollout,
        "point_residual_single": results.corrected_single_step_rollout,
    }
    for prefix, states in rollout_map.items():
        for index, name in enumerate(STATE_NAMES):
            rows[f"{prefix}_{name}"] = states[:, index].astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")


def export_force_query_csv(
    output_path: Path,
    segment: SegmentData,
    force_query_rollout: np.ndarray,
    query_tau: np.ndarray,
) -> None:
    rows: list[dict[str, float | int]] = []
    for step_index in range(force_query_rollout.shape[0]):
        start_time = float(segment.time[step_index])
        dt_value = float(segment.dt_values[step_index])
        for query_index, tau in enumerate(query_tau.tolist()):
            force_values = force_query_rollout[step_index, query_index]
            rows.append(
                {
                    "step_index": int(step_index),
                    "query_index": int(query_index),
                    "interval_start_time_s": start_time,
                    "dt_s": dt_value,
                    "query_tau": float(tau),
                    "query_time_s": float(start_time + tau * dt_value),
                    "delta_fx": float(force_values[0]),
                    "delta_fy": float(force_values[1]),
                    "delta_mz": float(force_values[2]),
                }
            )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")


def build_default_rollout_plot_styles() -> dict[str, dict[str, object]]:
    return {
        "Original": {"color": "black", "linewidth": 2.1, "linestyle": "-"},
        "Base Open-loop": {"color": "tab:blue", "linewidth": 1.4, "linestyle": "--"},
        "Point Residual Open-loop": {"color": "tab:orange", "linewidth": 1.8, "linestyle": "-"},
        "Base Single-step": {"color": "tab:green", "linewidth": 1.4, "linestyle": "--"},
        "Point Residual Single-step": {"color": "tab:red", "linewidth": 1.8, "linestyle": "-"},
    }


def plot_xy_trajectory_comparison(
    output_path: Path,
    rollout_series: list[tuple[str, np.ndarray]],
    title: str,
) -> None:
    styles = build_default_rollout_plot_styles()
    fig, axis = plt.subplots(figsize=(8.5, 7.0))
    for label, states in rollout_series:
        plot_kwargs = dict(styles.get(label, {}))
        axis.plot(states[:, 0], states[:, 1], label=label, **plot_kwargs)
    axis.set_title(title)
    axis.set_xlabel("X (m)")
    axis.set_ylabel("Y (m)")
    axis.grid(True, linestyle="--", alpha=0.35)
    axis.legend(loc="best")
    axis.set_aspect("equal", adjustable="box")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_open_loop_trajectory(
    output_path: Path,
    segment: SegmentData,
    nominal_rollout: np.ndarray,
    corrected_rollout: np.ndarray,
) -> None:
    plot_xy_trajectory_comparison(
        output_path,
        [
            ("Original", segment.real_rollout),
            ("Base Open-loop", nominal_rollout),
            ("Point Residual Open-loop", corrected_rollout),
        ],
        "No-trailer Truck Open-loop XY Trajectory",
    )


def plot_xyvr_comparison(
    output_path: Path,
    segment: SegmentData,
    rollout_series: list[tuple[str, np.ndarray]],
    title: str,
) -> None:
    styles = build_default_rollout_plot_styles()
    time_s = segment.time.astype(np.float32)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    xy_axis = axes[0, 0]
    vx_axis = axes[0, 1]
    vy_axis = axes[1, 0]
    r_axis = axes[1, 1]

    for label, states in rollout_series:
        plot_kwargs = dict(styles.get(label, {}))
        xy_axis.plot(states[:, 0], states[:, 1], label=label, **plot_kwargs)
        vx_axis.plot(time_s, states[:, 3], label=label, **plot_kwargs)
        vy_axis.plot(time_s, states[:, 4], label=label, **plot_kwargs)
        r_axis.plot(time_s, np.rad2deg(states[:, 5]), label=label, **plot_kwargs)

    xy_axis.set_title("XY Trajectory")
    xy_axis.set_xlabel("X (m)")
    xy_axis.set_ylabel("Y (m)")
    xy_axis.grid(True, linestyle="--", alpha=0.35)
    xy_axis.set_aspect("equal", adjustable="box")

    vx_axis.set_title("Vx")
    vx_axis.set_xlabel("Time (s)")
    vx_axis.set_ylabel("Vx (m/s)")
    vx_axis.grid(True, linestyle="--", alpha=0.35)

    vy_axis.set_title("Vy")
    vy_axis.set_xlabel("Time (s)")
    vy_axis.set_ylabel("Vy (m/s)")
    vy_axis.grid(True, linestyle="--", alpha=0.35)

    r_axis.set_title("Yaw Rate")
    r_axis.set_xlabel("Time (s)")
    r_axis.set_ylabel("r (deg/s)")
    r_axis.grid(True, linestyle="--", alpha=0.35)

    handles, labels = xy_axis.get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="upper center", ncol=min(len(labels), 3), frameon=False)
    fig.suptitle(title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_state_error_comparison(
    output_path: Path,
    segment: SegmentData,
    rollout_series: list[tuple[str, np.ndarray]],
    state_name: str,
    title: str | None = None,
) -> None:
    styles = build_default_rollout_plot_styles()
    time_s = segment.time.astype(np.float32)
    fig, axis = plt.subplots(figsize=(10, 5))
    for label, states in rollout_series:
        plot_kwargs = dict(styles.get(label, {}))
        error_series = compute_state_error_series(states, segment.real_rollout, state_name)
        axis.plot(time_s, error_series, label=label, **plot_kwargs)

    axis.axhline(0.0, color="black", linewidth=0.8, linestyle=":")
    axis.set_title(title or f"{state_name} Error Comparison")
    axis.set_xlabel("Time (s)")
    axis.set_ylabel(STATE_LABELS[state_name])
    axis.grid(True, linestyle="--", alpha=0.35)
    axis.legend(loc="best")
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
        axis.plot(segment.time, compute_state_error_series(corrected_rollout, segment.real_rollout, name), label="Point Residual", linewidth=1.6)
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


def compute_rollout_rmse_map(
    predicted_states: np.ndarray,
    reference_states: np.ndarray,
) -> dict[str, float]:
    rmse_map: dict[str, float] = {}
    for name in STATE_NAMES:
        error = compute_state_error_series(predicted_states, reference_states, name)
        rmse_map[name] = float(np.sqrt(np.mean(error ** 2)))
    return rmse_map


def export_rollout_rmse_text(
    output_path: Path,
    segment: SegmentData,
    results: PointResidualInferenceResults,
) -> None:
    sections = [
        ("Base Single-step RMSE", results.nominal_single_step_rollout),
        ("Point Residual Single-step RMSE", results.corrected_single_step_rollout),
        ("Base Open-loop RMSE", results.nominal_open_rollout),
        ("Point Residual Open-loop RMSE", results.corrected_open_rollout),
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Segment: {segment.segment_name}\n")
        handle.write(f"CSV: {segment.csv_path}\n\n")
        for title, rollout in sections:
            handle.write(f"{title}:\n")
            rmse_map = compute_rollout_rmse_map(rollout, segment.real_rollout)
            for name in STATE_NAMES:
                handle.write(f"  {name:<4} = {rmse_map[name]:.6f}\n")
            handle.write("\n")


def export_rmse_text(
    output_path: Path,
    segment: SegmentData,
    corrected_rollout: np.ndarray,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Segment: {segment.segment_name}\n")
        handle.write(f"CSV: {segment.csv_path}\n\n")
        handle.write("Point residual operator open-loop RMSE:\n")
        for name in STATE_NAMES:
            error = compute_state_error_series(corrected_rollout, segment.real_rollout, name)
            handle.write(f"  {name:<4} = {float(np.sqrt(np.mean(error ** 2))):.6f}\n")


def train_point_residual_model(
    train_segments: list[SegmentData],
    val_segments: list[SegmentData],
    *,
    output_dir: Path,
    checkpoint_path: Path,
    train_config: dict[str, float] | None = None,
    model_config: dict[str, object] | None = None,
    device: torch.device | None = None,
) -> dict[str, object]:
    train_config = dict(DEFAULT_POINT_RESIDUAL_TRAIN_CONFIG if train_config is None else train_config)
    model_config = dict(DEFAULT_POINT_RESIDUAL_MODEL_CONFIG if model_config is None else model_config)

    seed = int(train_config["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if device is None else device

    query_tau_np = validate_integration_query_tau(POINT_INTEGRATION_QUERY_TAU)
    query_tau_t = torch.as_tensor(query_tau_np, dtype=torch.float32, device=device)
    max_row_gap = max(int(train_config["max_row_gap"]), 1)
    branch_feature_names = build_point_branch_feature_names(max_row_gap)
    context_rng = np.random.default_rng(seed)
    val_rng = np.random.default_rng(seed + 1)

    dynamics = NominalTruckDynamics(TRUCK_PARAMS).to(device)
    dynamics.eval()

    context_windows = build_point_window_dataset(
        train_segments,
        window_size=int(train_config["window_size"]),
        stride=int(train_config["window_stride"]),
        query_tau=query_tau_np,
        max_row_gap=max_row_gap,
        rng=context_rng,
    )
    val_windows = build_point_window_dataset(
        val_segments,
        window_size=int(train_config["window_size"]),
        stride=int(train_config["window_stride"]),
        query_tau=query_tau_np,
        max_row_gap=max_row_gap,
        rng=val_rng,
    )

    branch_context_np = compute_branch_feature_context(context_windows.branch_raw, context_windows.transition_mask)
    trunk_context_np = compute_trunk_feature_context(context_windows.trunk_raw, context_windows.dense_state_mask)
    branch_context_t = np_context_to_torch(branch_context_np, device)
    trunk_context_t = np_context_to_torch(trunk_context_np, device)
    velocity_context = build_velocity_loss_context(
        context_windows.dense_true_states,
        context_windows.dense_state_mask,
        device,
    )

    val_loader = build_point_window_loader(
        val_windows,
        batch_size=int(train_config["batch_size"]),
        device=device,
        shuffle=False,
    )
    model = build_point_residual_model(model_config, branch_feature_names=branch_feature_names).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["learning_rate"]),
        weight_decay=float(train_config["weight_decay"]),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(int(train_config["epochs"]), 1),
        eta_min=float(train_config["min_learning_rate"]),
    )

    history: dict[str, list[float]] = {
        "train_total": [],
        "val_total": [],
        "train_velocity": [],
        "val_velocity": [],
        "train_force_reg": [],
        "val_force_reg": [],
        "train_force_smooth": [],
        "val_force_smooth": [],
        "learning_rate": [],
    }
    for name in STATE_NAMES:
        history[f"train_{name}_rmse"] = []
        history[f"val_{name}_rmse"] = []

    best_val_loss = float("inf")
    best_state_dict: dict[str, torch.Tensor] | None = None

    for epoch in range(1, int(train_config["epochs"]) + 1):
        epoch_rng = np.random.default_rng(seed + epoch)
        train_windows = build_point_window_dataset(
            train_segments,
            window_size=int(train_config["window_size"]),
            stride=int(train_config["window_stride"]),
            query_tau=query_tau_np,
            max_row_gap=max_row_gap,
            rng=epoch_rng,
        )
        train_loader = build_point_window_loader(
            train_windows,
            batch_size=int(train_config["batch_size"]),
            device=device,
            shuffle=True,
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        train_metrics = run_point_epoch(
            model,
            dynamics,
            train_loader,
            device,
            branch_context_t,
            trunk_context_t,
            velocity_context,
            train_config,
            query_tau_t,
            optimizer,
        )
        with torch.no_grad():
            val_metrics = run_point_epoch(
                model,
                dynamics,
                val_loader,
                device,
                branch_context_t,
                trunk_context_t,
                velocity_context,
                train_config,
                query_tau_t,
                None,
            )

        history["train_total"].append(train_metrics["total_loss"])
        history["val_total"].append(val_metrics["total_loss"])
        history["train_velocity"].append(train_metrics["velocity_loss"])
        history["val_velocity"].append(val_metrics["velocity_loss"])
        history["train_force_reg"].append(train_metrics["force_reg"])
        history["val_force_reg"].append(val_metrics["force_reg"])
        history["train_force_smooth"].append(train_metrics["force_smooth"])
        history["val_force_smooth"].append(val_metrics["force_smooth"])
        history["learning_rate"].append(current_lr)
        for name in STATE_NAMES:
            history[f"train_{name}_rmse"].append(train_metrics[f"{name}_rmse"])
            history[f"val_{name}_rmse"].append(val_metrics[f"{name}_rmse"])

        if np.isfinite(val_metrics["total_loss"]) and val_metrics["total_loss"] < best_val_loss:
            best_val_loss = float(val_metrics["total_loss"])
            best_state_dict = clone_state_dict(model)

        if epoch == 1 or epoch % 20 == 0 or epoch == int(train_config["epochs"]):
            print(
                f"epoch {epoch:03d} | train_total={train_metrics['total_loss']:.6f} | "
                f"val_total={val_metrics['total_loss']:.6f} | "
                f"lr={current_lr:.6e} | "
                f"val_vx_rmse={val_metrics['vx_rmse']:.5f} | "
                f"val_r_deg={np.rad2deg(val_metrics['r_rmse']):.4f}"
            )
        scheduler.step()

    if best_state_dict is None:
        raise RuntimeError("Training finished without a valid checkpoint.")

    model.load_state_dict(best_state_dict)
    payload = build_checkpoint_payload(
        model,
        branch_context_np,
        trunk_context_np,
        velocity_context,
        model_config,
        train_config,
        branch_feature_names,
        query_tau_np,
        best_val_loss,
    )
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, checkpoint_path)

    output_dir.mkdir(parents=True, exist_ok=True)
    history_csv = output_dir / "point_residual_training_history.csv"
    history_png = output_dir / "point_residual_training_history.png"
    save_training_history(history, history_csv)
    plot_training_history(history, history_png)

    return {
        "checkpoint_path": checkpoint_path,
        "history_csv": history_csv,
        "history_png": history_png,
        "best_val_loss": best_val_loss,
        "payload": payload,
    }


__all__ = [
    "PointResidualWindowDatasetArrays",
    "PointResidualInferenceResults",
    "build_nominal_and_corrected_rollout_on_segment",
    "build_point_residual_inference_results_on_segment",
    "build_point_residual_model",
    "build_point_window_dataset",
    "compute_state_error_series",
    "compute_rollout_rmse_map",
    "export_force_query_csv",
    "export_open_loop_csv",
    "export_rmse_text",
    "export_rollout_comparison_csv",
    "export_rollout_rmse_text",
    "load_point_residual_checkpoint",
    "plot_open_loop_state_errors",
    "plot_open_loop_trajectory",
    "plot_state_error_comparison",
    "plot_xy_trajectory_comparison",
    "plot_xyvr_comparison",
    "resolve_next_controls",
    "train_point_residual_model",
    "validate_integration_query_tau",
]
