from __future__ import annotations

import argparse
from pathlib import Path
import os

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from deeponet_truck.adv_tc_unet import AdvTCUNetForceOperator, MotionSequenceDiscriminator, build_force_scale
from deeponet_truck.config import (
    BRANCH_FEATURE_NAMES,
    CONTROL_NAMES,
    DEFAULT_MODEL_CONFIG,
    DEFAULT_TRAIN_CONFIG,
    DENSE_STATE_TIME_FRACTIONS,
    FORCE_QUERY_TIME_FRACTIONS,
    FORCE_RESIDUAL_NAMES,
    HISTORY_FRAME_COUNT,
    RK_STAGE_TIME_FRACTIONS,
    STATE_NAMES,
    TRUCK_PARAMS,
    TRUNK_FEATURE_NAMES,
)
from deeponet_truck.data import build_train_val_by_segments, discover_segment_csvs, load_no_trailer_segment
from deeponet_truck.dynamics import NominalTruckDynamics
from deeponet_truck.training import (
    apply_residual_gate,
    build_dataloaders,
    build_loss_context,
    build_window_dataset,
    compute_feature_context,
    compute_loss_components,
    compute_quiet_lateral_weight,
    compute_residual_gate,
    normalize_feature_windows,
    rollout_one_step_with_time_query_forces,
    save_checkpoint_payload,
    save_training_history,
)


CHECKPOINT_MODEL_TYPE = "adv_tc_unet_no_trailer_truck_history_force"
DISCRIMINATOR_FEATURE_NAMES = [
    "vx",
    "vy",
    "r",
    "front_wheel_angle_rad",
    "rear_drive_torque_sum",
    "time_fraction",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an adversarial TC-UNet residual-force operator for the no-trailer truck model.",
    )
    parser.add_argument("--input-path", type=Path, required=True, help="CSV file or directory containing train segments.")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "adv_tc_unet_training")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints") / "best_adv_tc_unet_no_trailer_truck.pth")
    parser.add_argument("--latest-checkpoint", type=Path, default=None)
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_TRAIN_CONFIG["val_ratio"])
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_CONFIG["seed"])
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_TRAIN_CONFIG["batch_size"])
    parser.add_argument("--learning-rate", type=float, default=3.0e-5)
    parser.add_argument("--d-learning-rate", type=float, default=1.0e-5)
    parser.add_argument("--min-learning-rate", type=float, default=DEFAULT_TRAIN_CONFIG["min_learning_rate"])
    parser.add_argument("--weight-decay", type=float, default=DEFAULT_TRAIN_CONFIG["weight_decay"])
    parser.add_argument("--gradient-clip-norm", type=float, default=DEFAULT_TRAIN_CONFIG["gradient_clip_norm"])
    parser.add_argument("--channels", type=int, default=64, help="TC-UNet base channels.")
    parser.add_argument("--levels", type=int, default=3, help="TC-UNet encoder/decoder levels.")
    parser.add_argument("--kernel-size", type=int, default=5, help="Odd temporal convolution kernel size.")
    parser.add_argument("--query-hidden-dim", type=int, default=96, help="Query/context fusion hidden dimension.")
    parser.add_argument("--dropout", type=float, default=0.02)
    parser.add_argument("--d-channels", type=int, default=64)
    parser.add_argument("--d-levels", type=int, default=3)
    parser.add_argument("--d-dropout", type=float, default=0.05)
    parser.add_argument("--adv-weight", type=float, default=0.02)
    parser.add_argument("--adv-start-epoch", type=int, default=20)
    parser.add_argument("--d-steps", type=int, default=1)
    parser.add_argument("--label-smoothing", type=float, default=0.1)
    parser.add_argument("--state-loss-weight", type=float, default=DEFAULT_TRAIN_CONFIG["state_loss_weight"])
    parser.add_argument("--dense-state-loss-weight", type=float, default=DEFAULT_TRAIN_CONFIG["dense_state_loss_weight"])
    parser.add_argument("--force-reg-weight", type=float, default=DEFAULT_TRAIN_CONFIG["force_reg_weight"])
    parser.add_argument("--force-smooth-weight", type=float, default=DEFAULT_TRAIN_CONFIG["force_smooth_weight"])
    parser.add_argument(
        "--quiet-vyr-constraint-weight",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["quiet_vyr_constraint_weight"],
    )
    parser.add_argument(
        "--quiet-force-constraint-weight",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["quiet_force_constraint_weight"],
    )
    return parser.parse_args()


def latest_checkpoint_path(checkpoint_path: Path) -> Path:
    return checkpoint_path.with_name(f"{checkpoint_path.stem}_latest{checkpoint_path.suffix}")


def clone_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    return {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}


def build_train_config(args: argparse.Namespace) -> dict[str, float]:
    train_config = dict(DEFAULT_TRAIN_CONFIG)
    train_config.update(
        {
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "learning_rate": float(args.learning_rate),
            "min_learning_rate": float(args.min_learning_rate),
            "weight_decay": float(args.weight_decay),
            "gradient_clip_norm": float(args.gradient_clip_norm),
            "state_loss_weight": float(args.state_loss_weight),
            "dense_state_loss_weight": float(args.dense_state_loss_weight),
            "force_reg_weight": float(args.force_reg_weight),
            "force_smooth_weight": float(args.force_smooth_weight),
            "quiet_vyr_constraint_weight": float(args.quiet_vyr_constraint_weight),
            "quiet_force_constraint_weight": float(args.quiet_force_constraint_weight),
            "val_ratio": float(args.val_ratio),
            "open_loop_val_interval": 0,
        }
    )
    return train_config


def build_model_config(args: argparse.Namespace) -> dict[str, object]:
    return {
        "base_channels": int(args.channels),
        "levels": int(args.levels),
        "kernel_size": int(args.kernel_size),
        "query_hidden_dim": int(args.query_hidden_dim),
        "dropout": float(args.dropout),
        "force_scale_factors": list(DEFAULT_MODEL_CONFIG["force_scale_factors"]),
    }


def build_discriminator_config(args: argparse.Namespace) -> dict[str, object]:
    return {
        "input_dim": len(DISCRIMINATOR_FEATURE_NAMES),
        "hidden_channels": int(args.d_channels),
        "levels": int(args.d_levels),
        "kernel_size": 3,
        "dropout": float(args.d_dropout),
        "feature_names": list(DISCRIMINATOR_FEATURE_NAMES),
    }


def build_model(model_config: dict[str, object]) -> AdvTCUNetForceOperator:
    force_scale = build_force_scale([float(value) for value in model_config["force_scale_factors"]])
    return AdvTCUNetForceOperator(
        branch_input_dim=len(BRANCH_FEATURE_NAMES),
        trunk_input_dim=len(TRUNK_FEATURE_NAMES),
        force_scale=force_scale,
        base_channels=int(model_config["base_channels"]),
        levels=int(model_config["levels"]),
        kernel_size=int(model_config["kernel_size"]),
        query_hidden_dim=int(model_config["query_hidden_dim"]),
        dropout=float(model_config["dropout"]),
    )


def build_discriminator(discriminator_config: dict[str, object]) -> MotionSequenceDiscriminator:
    return MotionSequenceDiscriminator(
        input_dim=int(discriminator_config["input_dim"]),
        hidden_channels=int(discriminator_config["hidden_channels"]),
        levels=int(discriminator_config["levels"]),
        kernel_size=int(discriminator_config["kernel_size"]),
        dropout=float(discriminator_config["dropout"]),
    )


def build_discriminator_context(
    initial_state: np.ndarray,
    control_seq: np.ndarray,
    dense_true_state: np.ndarray,
) -> dict[str, np.ndarray]:
    state_seq = np.concatenate([initial_state[:, None, :], dense_true_state], axis=1).astype(np.float32)
    control = control_seq[:, 0].astype(np.float32)
    rear_drive = (control[:, 3:4] + control[:, 4:5]).astype(np.float32)
    front_wheel = (control[:, 0:1] / float(TRUCK_PARAMS["steering_ratio"])).astype(np.float32)
    time_fraction = np.asarray([0.0, *DENSE_STATE_TIME_FRACTIONS], dtype=np.float32).reshape(1, -1, 1)
    time_fraction = np.repeat(time_fraction, state_seq.shape[0], axis=0)
    control_features = np.concatenate([front_wheel, rear_drive], axis=1)[:, None, :]
    control_features = np.repeat(control_features, state_seq.shape[1], axis=1)
    features = np.concatenate([state_seq[:, :, 3:6], control_features, time_fraction], axis=2)
    flat = features.reshape(-1, features.shape[-1])
    mean = flat.mean(axis=0).astype(np.float32)
    scale = np.maximum(flat.std(axis=0).astype(np.float32), 1.0e-6).astype(np.float32)
    return {"feature_mean": mean, "feature_scale": scale}


def discriminator_context_to_torch(context: dict[str, np.ndarray], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        "feature_mean": torch.as_tensor(context["feature_mean"].reshape(1, 1, -1), dtype=torch.float32, device=device),
        "feature_scale": torch.as_tensor(context["feature_scale"].reshape(1, 1, -1), dtype=torch.float32, device=device),
    }


def build_motion_sequence_features(
    state_seq: torch.Tensor,
    control_seq: torch.Tensor,
    context: dict[str, torch.Tensor],
) -> torch.Tensor:
    control = control_seq[:, 0]
    batch_size, step_count, _ = state_seq.shape
    rear_drive = (control[:, 3:4] + control[:, 4:5]).unsqueeze(1).expand(-1, step_count, -1)
    front_wheel = (control[:, 0:1] / float(TRUCK_PARAMS["steering_ratio"])).unsqueeze(1).expand(-1, step_count, -1)
    time_fraction = torch.as_tensor(
        [0.0, *DENSE_STATE_TIME_FRACTIONS],
        dtype=state_seq.dtype,
        device=state_seq.device,
    ).view(1, step_count, 1)
    time_fraction = time_fraction.expand(batch_size, -1, -1)
    features = torch.cat([state_seq[:, :, 3:6], front_wheel, rear_drive, time_fraction], dim=2)
    return (features - context["feature_mean"]) / context["feature_scale"]


def bce_loss(logits: torch.Tensor, target_value: float) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, torch.full_like(logits, float(target_value)))


def set_requires_grad(module: nn.Module, value: bool) -> None:
    for parameter in module.parameters():
        parameter.requires_grad_(value)


def forward_supervised(
    model: AdvTCUNetForceOperator,
    dynamics: NominalTruckDynamics,
    batch: tuple[torch.Tensor, ...],
    loss_context: dict[str, torch.Tensor],
    train_config: dict[str, float],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    (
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
    ) = (item.to(device) for item in batch)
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
    losses = compute_loss_components(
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
    losses.update(
        {
            "predicted_dense_state": predicted_dense_state,
            "true_dense_state": dense_true_state_batch,
            "initial_state": initial_state_batch,
            "control_seq": control_seq_batch,
            "residual_gate_mean": torch.mean(residual_gate),
            "quiet_lateral_mean": torch.mean(quiet_lateral_weight),
        }
    )
    return losses


def run_validation(
    model: AdvTCUNetForceOperator,
    dynamics: NominalTruckDynamics,
    loader: DataLoader,
    device: torch.device,
    loss_context: dict[str, torch.Tensor],
    train_config: dict[str, float],
) -> dict[str, float]:
    model.eval()
    totals: dict[str, float] = {
        "total_loss": 0.0,
        "state_loss": 0.0,
        "dense_state_loss": 0.0,
        "force_reg": 0.0,
        "force_smooth": 0.0,
    }
    count = 0
    with torch.no_grad():
        for batch in loader:
            losses = forward_supervised(model, dynamics, batch, loss_context, train_config, device)
            batch_size = int(losses["initial_state"].shape[0])
            count += batch_size
            for key in totals:
                totals[key] += float(losses[key].detach().cpu()) * batch_size
    return {key: value / max(count, 1) for key, value in totals.items()}


def train_adversarial(
    model: AdvTCUNetForceOperator,
    discriminator: MotionSequenceDiscriminator,
    dynamics: NominalTruckDynamics,
    train_loader: DataLoader,
    val_loader: DataLoader,
    loss_context: dict[str, torch.Tensor],
    discriminator_context: dict[str, np.ndarray],
    train_config: dict[str, float],
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, list[float]], dict[str, torch.Tensor], dict[str, torch.Tensor], float, int]:
    optimizer_g = torch.optim.AdamW(model.parameters(), lr=float(args.learning_rate), weight_decay=float(args.weight_decay))
    optimizer_d = torch.optim.AdamW(discriminator.parameters(), lr=float(args.d_learning_rate), weight_decay=float(args.weight_decay))
    scheduler_g = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer_g,
        T_max=max(1, int(args.epochs)),
        eta_min=float(args.min_learning_rate),
    )
    d_context = discriminator_context_to_torch(discriminator_context, device)
    history: dict[str, list[float]] = {
        "train_total": [],
        "train_supervised": [],
        "train_adv": [],
        "train_d": [],
        "val_total": [],
        "val_state": [],
        "val_dense_state": [],
        "val_force_reg": [],
        "val_force_smooth": [],
        "learning_rate": [],
        "adv_active": [],
    }
    best_state: dict[str, torch.Tensor] | None = None
    best_discriminator_state: dict[str, torch.Tensor] | None = None
    best_val = float("inf")
    best_epoch = 0

    for epoch in range(1, int(args.epochs) + 1):
        model.train()
        discriminator.train()
        adv_active = bool(float(args.adv_weight) > 0.0 and epoch >= int(args.adv_start_epoch))
        train_supervised_sum = 0.0
        train_total_sum = 0.0
        train_adv_sum = 0.0
        train_d_sum = 0.0
        sample_count = 0
        for batch in train_loader:
            # Discriminator update.
            d_loss = torch.zeros((), dtype=torch.float32, device=device)
            if adv_active:
                set_requires_grad(discriminator, True)
                for _ in range(max(1, int(args.d_steps))):
                    optimizer_d.zero_grad(set_to_none=True)
                    with torch.no_grad():
                        d_forward = forward_supervised(model, dynamics, batch, loss_context, train_config, device)
                        fake_seq = torch.cat([d_forward["initial_state"].unsqueeze(1), d_forward["predicted_dense_state"]], dim=1)
                        real_seq = torch.cat([d_forward["initial_state"].unsqueeze(1), d_forward["true_dense_state"]], dim=1)
                        control_seq = d_forward["control_seq"]
                    real_features = build_motion_sequence_features(real_seq, control_seq, d_context)
                    fake_features = build_motion_sequence_features(fake_seq.detach(), control_seq, d_context)
                    real_target = 1.0 - float(np.clip(args.label_smoothing, 0.0, 0.4))
                    d_loss = 0.5 * (
                        bce_loss(discriminator(real_features), real_target)
                        + bce_loss(discriminator(fake_features), 0.0)
                    )
                    d_loss.backward()
                    torch.nn.utils.clip_grad_norm_(discriminator.parameters(), float(args.gradient_clip_norm))
                    optimizer_d.step()

            # Generator update.
            set_requires_grad(discriminator, False)
            optimizer_g.zero_grad(set_to_none=True)
            losses = forward_supervised(model, dynamics, batch, loss_context, train_config, device)
            adv_loss = torch.zeros((), dtype=torch.float32, device=device)
            if adv_active:
                fake_seq = torch.cat([losses["initial_state"].unsqueeze(1), losses["predicted_dense_state"]], dim=1)
                fake_features = build_motion_sequence_features(fake_seq, losses["control_seq"], d_context)
                adv_loss = bce_loss(discriminator(fake_features), 1.0)
            total_loss = losses["total_loss"] + float(args.adv_weight) * adv_loss
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(args.gradient_clip_norm))
            optimizer_g.step()
            set_requires_grad(discriminator, True)

            batch_size = int(losses["initial_state"].shape[0])
            sample_count += batch_size
            train_supervised_sum += float(losses["total_loss"].detach().cpu()) * batch_size
            train_total_sum += float(total_loss.detach().cpu()) * batch_size
            train_adv_sum += float(adv_loss.detach().cpu()) * batch_size
            train_d_sum += float(d_loss.detach().cpu()) * batch_size

        val_metrics = run_validation(model, dynamics, val_loader, device, loss_context, train_config)
        scheduler_g.step()
        epoch_train_supervised = train_supervised_sum / max(sample_count, 1)
        epoch_train_total = train_total_sum / max(sample_count, 1)
        epoch_train_adv = train_adv_sum / max(sample_count, 1)
        epoch_train_d = train_d_sum / max(sample_count, 1)

        history["train_total"].append(epoch_train_total)
        history["train_supervised"].append(epoch_train_supervised)
        history["train_adv"].append(epoch_train_adv)
        history["train_d"].append(epoch_train_d)
        history["val_total"].append(float(val_metrics["total_loss"]))
        history["val_state"].append(float(val_metrics["state_loss"]))
        history["val_dense_state"].append(float(val_metrics["dense_state_loss"]))
        history["val_force_reg"].append(float(val_metrics["force_reg"]))
        history["val_force_smooth"].append(float(val_metrics["force_smooth"]))
        history["learning_rate"].append(float(optimizer_g.param_groups[0]["lr"]))
        history["adv_active"].append(1.0 if adv_active else 0.0)

        if float(val_metrics["total_loss"]) < best_val:
            best_val = float(val_metrics["total_loss"])
            best_epoch = int(epoch)
            best_state = clone_state_dict(model)
            best_discriminator_state = clone_state_dict(discriminator)

        if epoch <= 10 or epoch % 20 == 0 or epoch == int(args.epochs):
            print(
                f"epoch {epoch:04d}/{int(args.epochs)} | "
                f"train_total={epoch_train_total:.6f} | train_sup={epoch_train_supervised:.6f} | "
                f"adv={epoch_train_adv:.6f} | d={epoch_train_d:.6f} | "
                f"val_total={val_metrics['total_loss']:.6f} | val_state={val_metrics['state_loss']:.6f} | "
                f"lr={optimizer_g.param_groups[0]['lr']:.6e} | adv_active={int(adv_active)}"
            )

    if best_state is None or best_discriminator_state is None:
        raise RuntimeError("Training finished without a valid best state.")
    return history, best_state, best_discriminator_state, best_val, best_epoch


def plot_history(history: dict[str, list[float]], output_path: Path) -> None:
    epochs = np.arange(1, len(history["train_total"]) + 1)
    fig, axes = plt.subplots(2, 2, figsize=(15, 9))
    axes = axes.ravel()
    for key in ("train_total", "train_supervised", "val_total"):
        values = np.asarray(history[key], dtype=np.float64)
        axes[0].plot(epochs, np.log10(np.maximum(values, 1.0e-12)), label=key)
    axes[0].set_title("Loss log10")
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].plot(epochs, history["train_adv"], label="train_adv")
    axes[1].plot(epochs, history["train_d"], label="train_d")
    axes[1].set_title("Adversarial terms")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    axes[2].plot(epochs, history["val_state"], label="val_state")
    axes[2].plot(epochs, history["val_dense_state"], label="val_dense_state")
    axes[2].set_title("Validation supervised parts")
    axes[2].grid(True, linestyle="--", alpha=0.35)
    axes[2].legend()

    axes[3].plot(epochs, history["learning_rate"], label="learning_rate")
    axes[3].plot(epochs, history["adv_active"], label="adv_active")
    axes[3].set_title("Schedule")
    axes[3].grid(True, linestyle="--", alpha=0.35)
    axes[3].legend()
    for axis in axes:
        axis.set_xlabel("Epoch")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def build_checkpoint_payload(
    model: AdvTCUNetForceOperator,
    discriminator: MotionSequenceDiscriminator,
    model_config: dict[str, object],
    discriminator_config: dict[str, object],
    train_config: dict[str, float],
    branch_context: dict[str, np.ndarray],
    trunk_context: dict[str, np.ndarray],
    discriminator_context: dict[str, np.ndarray],
    loss_context: dict[str, torch.Tensor],
    best_val_loss: float,
    best_epoch: int,
    history: dict[str, list[float]],
    *,
    state_dict: dict[str, torch.Tensor] | None = None,
    discriminator_state_dict: dict[str, torch.Tensor] | None = None,
) -> dict[str, object]:
    return {
        "model_type": CHECKPOINT_MODEL_TYPE,
        "operator_form": "adv_tc_unet_history_branch_time_query_force",
        "paper_reference": "Nature Communications 2026 adv-NO: supervised operator learning plus discriminator loss",
        "history_frame_count": int(HISTORY_FRAME_COUNT),
        "branch_frame_count": int(HISTORY_FRAME_COUNT + 1),
        "force_query_time_fractions": list(FORCE_QUERY_TIME_FRACTIONS),
        "dense_state_time_fractions": list(DENSE_STATE_TIME_FRACTIONS),
        "rk_stage_time_fractions": list(RK_STAGE_TIME_FRACTIONS),
        "state_dict": clone_state_dict(model) if state_dict is None else state_dict,
        "discriminator_state_dict": clone_state_dict(discriminator)
        if discriminator_state_dict is None
        else discriminator_state_dict,
        "model_config": dict(model_config),
        "discriminator_config": dict(discriminator_config),
        "train_config": dict(train_config),
        "truck_params": dict(TRUCK_PARAMS),
        "branch_feature_names": list(BRANCH_FEATURE_NAMES),
        "trunk_feature_names": list(TRUNK_FEATURE_NAMES),
        "force_residual_names": list(FORCE_RESIDUAL_NAMES),
        "discriminator_feature_names": list(DISCRIMINATOR_FEATURE_NAMES),
        "branch_context": {key: value.astype(np.float32) for key, value in branch_context.items()},
        "trunk_context": {key: value.astype(np.float32) for key, value in trunk_context.items()},
        "discriminator_context": {key: value.astype(np.float32) for key, value in discriminator_context.items()},
        "loss_context": {
            "state_scale": loss_context["state_scale"].detach().cpu().numpy().reshape(-1).astype(np.float32),
            "derivative_scale": loss_context["derivative_scale"].detach().cpu().numpy().reshape(-1).astype(np.float32),
            "channel_weight": loss_context["channel_weight"].detach().cpu().numpy().reshape(-1).astype(np.float32),
        },
        "adversarial_config": {
            "adv_weight": float(train_config.get("adv_weight", 0.0)),
            "adv_start_epoch": int(train_config.get("adv_start_epoch", 0)),
            "d_steps": int(train_config.get("d_steps", 1)),
            "label_smoothing": float(train_config.get("label_smoothing", 0.0)),
        },
        "best_val_loss": float(best_val_loss),
        "best_epoch": int(best_epoch),
        "history": {key: [float(value) for value in values] for key, values in history.items()},
    }


def main() -> None:
    args = parse_args()
    if int(args.kernel_size) % 2 == 0:
        raise ValueError("--kernel-size must be odd.")
    np.random.seed(int(args.seed))
    torch.manual_seed(int(args.seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")

    csv_paths = discover_segment_csvs(args.input_path)
    segments = [load_no_trailer_segment(path) for path in csv_paths]
    train_segments, val_segments = build_train_val_by_segments(segments, float(args.val_ratio), int(args.seed))
    print(f"loaded segments = {len(segments)} | train = {len(train_segments)} | val = {len(val_segments)}")

    train_config = build_train_config(args)
    train_config.update(
        {
            "adv_weight": float(args.adv_weight),
            "adv_start_epoch": int(args.adv_start_epoch),
            "d_steps": int(args.d_steps),
            "label_smoothing": float(args.label_smoothing),
        }
    )
    model_config = build_model_config(args)
    discriminator_config = build_discriminator_config(args)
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
    discriminator_context = build_discriminator_context(
        train_windows.initial_state,
        train_windows.control_seq,
        train_windows.dense_true_state,
    )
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
    print(f"train windows = {train_windows.branch_raw.shape[0]} | val windows = {val_windows.branch_raw.shape[0]}")

    model = build_model(model_config).to(device)
    discriminator = build_discriminator(discriminator_config).to(device)
    history, best_state, best_d_state, best_val, best_epoch = train_adversarial(
        model,
        discriminator,
        dynamics,
        train_loader,
        val_loader,
        loss_context,
        discriminator_context,
        train_config,
        args,
        device,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    history_csv = args.output_dir / "adv_tc_unet_training_history.csv"
    history_png = args.output_dir / "adv_tc_unet_training_history.png"
    save_training_history(history, history_csv)
    plot_history(history, history_png)

    best_payload = build_checkpoint_payload(
        model,
        discriminator,
        model_config,
        discriminator_config,
        train_config,
        branch_context,
        trunk_context,
        discriminator_context,
        loss_context,
        best_val,
        best_epoch,
        history,
        state_dict=best_state,
        discriminator_state_dict=best_d_state,
    )
    latest_payload = build_checkpoint_payload(
        model,
        discriminator,
        model_config,
        discriminator_config,
        train_config,
        branch_context,
        trunk_context,
        discriminator_context,
        loss_context,
        float(history["val_total"][-1]),
        int(len(history["val_total"])),
        history,
    )
    checkpoint_path = Path(args.checkpoint)
    latest_path = latest_checkpoint_path(checkpoint_path) if args.latest_checkpoint is None else Path(args.latest_checkpoint)
    save_checkpoint_payload(best_payload, checkpoint_path)
    save_checkpoint_payload(latest_payload, latest_path)

    print(f"checkpoint saved to: {checkpoint_path}")
    print(f"latest checkpoint saved to: {latest_path}")
    print(f"history csv: {history_csv}")
    print(f"history png: {history_png}")
    print(f"best epoch: {best_epoch} | best val loss: {best_val:.6f}")


if __name__ == "__main__":
    main()
