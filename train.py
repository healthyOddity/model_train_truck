from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import torch

from deeponet_truck.config import DEFAULT_MODEL_CONFIG, DEFAULT_TRAIN_CONFIG, TRUCK_PARAMS
from deeponet_truck.data import build_train_val_by_segments, discover_segment_csvs, load_no_trailer_segment
from deeponet_truck.training import default_latest_checkpoint_path, train_model


def strip_latest_suffix(checkpoint_path: Path) -> Path:
    if checkpoint_path.stem.endswith("_latest"):
        return checkpoint_path.with_name(f"{checkpoint_path.stem[:-len('_latest')]}{checkpoint_path.suffix}")
    return checkpoint_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a history-force PI-DeepONet for the no-trailer truck dynamics model.",
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        required=True,
        help="A csv file or a directory containing control_and_trajectory.csv or *_train_segment_*.csv files.",
    )
    parser.add_argument(
        "--val-input-path",
        "--val_input_path",
        dest="val_input_path",
        type=Path,
        default=None,
        help=(
            "Optional csv file or directory used only for validation and open-loop checkpoint selection. "
            "When set, all --input-path segments are used for training."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs") / "training",
        help="Directory for training history exports.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints") / "best_pi_deeponet_no_trailer_truck.pth",
        help="Checkpoint output path.",
    )
    parser.add_argument(
        "--latest-checkpoint",
        "--latest_checkpoint",
        dest="latest_checkpoint",
        type=Path,
        default=None,
        help="Latest training-state checkpoint path. Defaults to <checkpoint-stem>_latest.pth.",
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume training from the latest checkpoint, or from --resume-from if provided.",
    )
    parser.add_argument(
        "--resume-from",
        "--resume_from",
        dest="resume_from",
        type=Path,
        default=None,
        help="Explicit training-state checkpoint to resume from.",
    )
    parser.add_argument(
        "--warm-start-from",
        "--warm_start_from",
        "--warm-start",
        "--warm_start",
        dest="warm_start_from",
        type=Path,
        default=None,
        help=(
            "Load only model weights from this checkpoint and start a fresh fine-tuning run. "
            "Optimizer, epoch counter, and history are not restored."
        ),
    )
    parser.add_argument(
        "--extra-epochs",
        "--extra_epochs",
        dest="extra_epochs",
        type=int,
        default=None,
        help="Resume from a checkpoint and train this many additional epochs.",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_TRAIN_CONFIG["epochs"])
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=DEFAULT_TRAIN_CONFIG["batch_size"])
    parser.add_argument(
        "--learning-rate",
        "--learning_rate",
        dest="learning_rate",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["learning_rate"],
    )
    parser.add_argument(
        "--lr-scheduler",
        "--lr_scheduler",
        dest="lr_scheduler",
        choices=("cosine", "none"),
        default=DEFAULT_TRAIN_CONFIG["lr_scheduler"],
        help="Learning-rate scheduler. Use 'none' to keep a constant learning rate.",
    )
    parser.add_argument(
        "--min-learning-rate",
        "--min_learning_rate",
        "--min-lr",
        "--min_lr",
        dest="min_learning_rate",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["min_learning_rate"],
        help="Minimum learning rate for cosine annealing.",
    )
    parser.add_argument(
        "--weight-decay",
        "--weight_decay",
        dest="weight_decay",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["weight_decay"],
    )
    parser.add_argument(
        "--window-size",
        "--window_size",
        dest="window_size",
        type=int,
        default=DEFAULT_TRAIN_CONFIG["window_size"],
        help="Fixed at 11 for the history-force layout: 9 history rows + current row + next row.",
    )
    parser.add_argument(
        "--window-stride",
        "--window_stride",
        dest="window_stride",
        type=int,
        default=DEFAULT_TRAIN_CONFIG["window_stride"],
        help="Fixed at 1 for this layout; every contiguous 11-row window is used.",
    )
    parser.add_argument(
        "--fixed-dt-s",
        "--fixed_dt_s",
        dest="fixed_dt_s",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["fixed_dt_s"],
        help="Assumed constant sample interval in seconds.",
    )
    parser.add_argument("--val-ratio", type=float, default=DEFAULT_TRAIN_CONFIG["val_ratio"])
    parser.add_argument("--seed", type=int, default=DEFAULT_TRAIN_CONFIG["seed"])
    parser.add_argument(
        "--steering-ratio",
        "--steering_ratio",
        dest="steering_ratio",
        type=float,
        default=TRUCK_PARAMS["steering_ratio"],
        help="Steering wheel to front road-wheel angle ratio used by nominal dynamics and branch features.",
    )
    parser.add_argument(
        "--early-stopping-patience",
        "--early_stopping_patience",
        dest="early_stopping_patience",
        type=int,
        default=DEFAULT_TRAIN_CONFIG["early_stopping_patience"],
        help="Stop when val_total has not improved for this many epochs. Use 0 to disable.",
    )
    parser.add_argument(
        "--early-stopping-min-delta",
        "--early_stopping_min_delta",
        dest="early_stopping_min_delta",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["early_stopping_min_delta"],
        help="Minimum val_total improvement required to reset early stopping patience.",
    )
    parser.add_argument(
        "--max-steps",
        "--max_steps",
        dest="max_steps",
        type=int,
        default=DEFAULT_TRAIN_CONFIG["max_steps"],
        help="Stop after this many optimizer update steps. Use 0 to disable.",
    )
    parser.add_argument(
        "--target-loss",
        "--target_loss",
        dest="target_loss",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["target_loss"],
        help="Stop when the selected loss metric is <= this value. Use 0 to disable.",
    )
    parser.add_argument(
        "--target-loss-metric",
        "--target_loss_metric",
        dest="target_loss_metric",
        choices=("train_total", "val_total", "selection_score"),
        default=DEFAULT_TRAIN_CONFIG["target_loss_metric"],
        help="Loss metric used by --target-loss.",
    )
    parser.add_argument("--dense-state-loss-weight", type=float, default=DEFAULT_TRAIN_CONFIG["dense_state_loss_weight"])
    parser.add_argument(
        "--force-reg-channel-weights",
        "--force_reg_channel_weights",
        dest="force_reg_channel_weights",
        type=float,
        nargs=3,
        default=DEFAULT_TRAIN_CONFIG["force_reg_channel_weights"],
        metavar=("FX", "FY", "MZ"),
        help="Per-channel weights for residual force magnitude regularization.",
    )
    parser.add_argument(
        "--force-smooth-channel-weights",
        "--force_smooth_channel_weights",
        dest="force_smooth_channel_weights",
        type=float,
        nargs=3,
        default=DEFAULT_TRAIN_CONFIG["force_smooth_channel_weights"],
        metavar=("FX", "FY", "MZ"),
        help="Per-channel weights for residual force time-query smoothness regularization.",
    )
    parser.add_argument(
        "--disable-residual-gate",
        "--disable_residual_gate",
        dest="disable_residual_gate",
        action="store_true",
        help="Disable the low-speed residual gate.",
    )
    parser.add_argument(
        "--residual-gate-min",
        "--residual_gate_min",
        dest="residual_gate_min",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["residual_gate_min"],
        help="Minimum multiplier for gated residual forces.",
    )
    parser.add_argument(
        "--residual-gate-speed-off-mps",
        "--residual_gate_speed_off_mps",
        dest="residual_gate_speed_off_mps",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["residual_gate_speed_off_mps"],
        help="Speed below which the speed part of the residual gate is closed.",
    )
    parser.add_argument(
        "--residual-gate-speed-on-mps",
        "--residual_gate_speed_on_mps",
        dest="residual_gate_speed_on_mps",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["residual_gate_speed_on_mps"],
        help="Speed above which the speed part of the residual gate is open.",
    )
    parser.add_argument(
        "--residual-gate-yawrate-off-degps",
        "--residual_gate_yawrate_off_degps",
        dest="residual_gate_yawrate_off_degps",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["residual_gate_yawrate_off_degps"],
        help="Yaw-rate magnitude below which the yaw-rate part of the residual gate is closed.",
    )
    parser.add_argument(
        "--residual-gate-yawrate-on-degps",
        "--residual_gate_yawrate_on_degps",
        dest="residual_gate_yawrate_on_degps",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["residual_gate_yawrate_on_degps"],
        help="Yaw-rate magnitude above which the yaw-rate part of the residual gate is open.",
    )
    parser.add_argument(
        "--residual-gate-steer-off-deg",
        "--residual_gate_steer_off_deg",
        dest="residual_gate_steer_off_deg",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["residual_gate_steer_off_deg"],
        help="Road-wheel angle magnitude below which the steering part of the residual gate is closed.",
    )
    parser.add_argument(
        "--residual-gate-steer-on-deg",
        "--residual_gate_steer_on_deg",
        dest="residual_gate_steer_on_deg",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["residual_gate_steer_on_deg"],
        help="Road-wheel angle magnitude above which the steering part of the residual gate is open.",
    )
    parser.add_argument(
        "--residual-gate-torque-off-nm",
        "--residual_gate_torque_off_nm",
        dest="residual_gate_torque_off_nm",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["residual_gate_torque_off_nm"],
        help="Rear-drive torque sum below which the torque part of the residual gate is closed.",
    )
    parser.add_argument(
        "--residual-gate-torque-on-nm",
        "--residual_gate_torque_on_nm",
        dest="residual_gate_torque_on_nm",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["residual_gate_torque_on_nm"],
        help="Rear-drive torque sum above which the torque part of the residual gate is open.",
    )
    parser.add_argument(
        "--quiet-vyr-constraint-weight",
        "--quiet_vyr_constraint_weight",
        dest="quiet_vyr_constraint_weight",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["quiet_vyr_constraint_weight"],
        help="Extra vy/r error constraint weight when lateral excitation is quiet.",
    )
    parser.add_argument(
        "--quiet-force-constraint-weight",
        "--quiet_force_constraint_weight",
        dest="quiet_force_constraint_weight",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["quiet_force_constraint_weight"],
        help="Extra Fy/Mz residual regularization weight when lateral excitation is quiet.",
    )
    parser.add_argument(
        "--quiet-vyr-channel-weights",
        "--quiet_vyr_channel_weights",
        dest="quiet_vyr_channel_weights",
        type=float,
        nargs=2,
        default=DEFAULT_TRAIN_CONFIG["quiet_vyr_channel_weights"],
        metavar=("VY", "R"),
        help="Per-channel weights for quiet-lateral vy/r constraints.",
    )
    parser.add_argument(
        "--quiet-force-channel-weights",
        "--quiet_force_channel_weights",
        dest="quiet_force_channel_weights",
        type=float,
        nargs=3,
        default=DEFAULT_TRAIN_CONFIG["quiet_force_channel_weights"],
        metavar=("FX", "FY", "MZ"),
        help="Per-channel weights for quiet-lateral residual force regularization.",
    )
    parser.add_argument(
        "--open-loop-val-interval",
        "--open_loop_val_interval",
        dest="open_loop_val_interval",
        type=int,
        default=DEFAULT_TRAIN_CONFIG["open_loop_val_interval"],
        help="Run fixed validation-segment open-loop rollout every N epochs. Use 0 to disable.",
    )
    parser.add_argument(
        "--open-loop-val-max-segments",
        "--open_loop_val_max_segments",
        dest="open_loop_val_max_segments",
        type=int,
        default=DEFAULT_TRAIN_CONFIG["open_loop_val_max_segments"],
        help="Maximum fixed validation segments per condition used for in-training open-loop checkpoint selection.",
    )
    parser.add_argument(
        "--open-loop-selection-mode",
        "--open_loop_selection_mode",
        dest="open_loop_selection_mode",
        choices=("macro", "micro"),
        default=DEFAULT_TRAIN_CONFIG["open_loop_selection_mode"],
        help="Use condition-balanced macro or sample-weighted micro open-loop score for checkpoint selection.",
    )
    parser.add_argument(
        "--open-loop-val-weight",
        "--open_loop_val_weight",
        dest="open_loop_val_weight",
        type=float,
        default=DEFAULT_TRAIN_CONFIG["open_loop_val_weight"],
        help="Weight for open-loop validation score in selection_score = val_total + weight * open_loop_score.",
    )
    parser.add_argument("--latent-dim", type=int, default=DEFAULT_MODEL_CONFIG["latent_dim"])
    parser.add_argument("--branch-hidden", type=int, nargs="+", default=DEFAULT_MODEL_CONFIG["branch_hidden_dims"])
    parser.add_argument("--trunk-hidden", type=int, nargs="+", default=DEFAULT_MODEL_CONFIG["trunk_hidden_dims"])
    parser.add_argument("--dropout", type=float, default=DEFAULT_MODEL_CONFIG["dropout"])
    parser.add_argument(
        "--force-scale-factors",
        "--force_scale_factors",
        dest="force_scale_factors",
        type=float,
        nargs=3,
        default=DEFAULT_MODEL_CONFIG["force_scale_factors"],
        metavar=("FX", "FY", "MZ"),
        help="Residual force limits as [fx/(m*g), fy/(m*g), mz/(m*g*wheelbase)].",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    TRUCK_PARAMS["steering_ratio"] = float(args.steering_ratio)
    csv_paths = discover_segment_csvs(args.input_path)
    segments = []
    for csv_path in csv_paths:
        try:
            segments.append(load_no_trailer_segment(csv_path))
        except Exception as exc:
            print(f"[skip] {csv_path}: {exc}")

    if len(segments) < 1:
        raise RuntimeError("No valid no-trailer segments were loaded.")

    if args.val_input_path is None:
        train_segments, val_segments = build_train_val_by_segments(segments, float(args.val_ratio), int(args.seed))
    else:
        val_csv_paths = discover_segment_csvs(args.val_input_path)
        val_segments = []
        for csv_path in val_csv_paths:
            try:
                val_segments.append(load_no_trailer_segment(csv_path))
            except Exception as exc:
                print(f"[skip val] {csv_path}: {exc}")
        if len(val_segments) < 1:
            raise RuntimeError("No valid validation segments were loaded from --val-input-path.")
        train_segments = list(segments)

    train_config = dict(DEFAULT_TRAIN_CONFIG)
    train_config.update(
        {
            "seed": int(args.seed),
            "epochs": int(args.epochs),
            "batch_size": int(args.batch_size),
            "learning_rate": float(args.learning_rate),
            "lr_scheduler": str(args.lr_scheduler),
            "min_learning_rate": float(args.min_learning_rate),
            "weight_decay": float(args.weight_decay),
            "window_size": int(args.window_size),
            "window_stride": int(args.window_stride),
            "fixed_dt_s": float(args.fixed_dt_s),
            "val_ratio": float(args.val_ratio),
            "early_stopping_patience": int(args.early_stopping_patience),
            "early_stopping_min_delta": float(args.early_stopping_min_delta),
            "max_steps": int(args.max_steps),
            "target_loss": float(args.target_loss),
            "target_loss_metric": str(args.target_loss_metric),
            "dense_state_loss_weight": float(args.dense_state_loss_weight),
            "force_reg_channel_weights": [float(value) for value in args.force_reg_channel_weights],
            "force_smooth_channel_weights": [float(value) for value in args.force_smooth_channel_weights],
            "residual_gate_enabled": not bool(args.disable_residual_gate),
            "residual_gate_min": float(args.residual_gate_min),
            "residual_gate_speed_off_mps": float(args.residual_gate_speed_off_mps),
            "residual_gate_speed_on_mps": float(args.residual_gate_speed_on_mps),
            "residual_gate_yawrate_off_degps": float(args.residual_gate_yawrate_off_degps),
            "residual_gate_yawrate_on_degps": float(args.residual_gate_yawrate_on_degps),
            "residual_gate_steer_off_deg": float(args.residual_gate_steer_off_deg),
            "residual_gate_steer_on_deg": float(args.residual_gate_steer_on_deg),
            "residual_gate_torque_off_nm": float(args.residual_gate_torque_off_nm),
            "residual_gate_torque_on_nm": float(args.residual_gate_torque_on_nm),
            "quiet_vyr_constraint_weight": float(args.quiet_vyr_constraint_weight),
            "quiet_force_constraint_weight": float(args.quiet_force_constraint_weight),
            "quiet_vyr_channel_weights": [float(value) for value in args.quiet_vyr_channel_weights],
            "quiet_force_channel_weights": [float(value) for value in args.quiet_force_channel_weights],
            "open_loop_val_interval": int(args.open_loop_val_interval),
            "open_loop_val_max_segments": int(args.open_loop_val_max_segments),
            "open_loop_selection_mode": str(args.open_loop_selection_mode),
            "open_loop_val_weight": float(args.open_loop_val_weight),
        }
    )
    model_config = dict(DEFAULT_MODEL_CONFIG)
    model_config.update(
        {
            "latent_dim": int(args.latent_dim),
            "branch_hidden_dims": [int(value) for value in args.branch_hidden],
            "trunk_hidden_dims": [int(value) for value in args.trunk_hidden],
            "dropout": float(args.dropout),
            "force_scale_factors": [float(value) for value in args.force_scale_factors],
        }
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device = {device}")
    print(f"steering_ratio = {TRUCK_PARAMS['steering_ratio']}")
    print(f"loaded segments = {len(segments)} | train = {len(train_segments)} | val = {len(val_segments)}")
    if args.warm_start_from is not None and (args.resume or args.resume_from is not None or args.extra_epochs is not None):
        raise ValueError("--warm-start-from cannot be combined with --resume, --resume-from, or --extra-epochs.")

    checkpoint_path = Path(args.checkpoint)
    checkpoint_is_latest = checkpoint_path.stem.endswith("_latest")
    if checkpoint_is_latest and args.latest_checkpoint is None:
        print(
            "[checkpoint] --checkpoint points to a *_latest file; "
            "using it as the latest checkpoint and saving best checkpoint without the _latest suffix."
        )
        latest_checkpoint = checkpoint_path
        checkpoint_path = strip_latest_suffix(checkpoint_path)
    else:
        latest_checkpoint = args.latest_checkpoint or default_latest_checkpoint_path(checkpoint_path)

    resume_checkpoint = args.resume_from
    if args.resume and resume_checkpoint is None:
        resume_checkpoint = latest_checkpoint
    if args.extra_epochs is not None:
        if int(args.extra_epochs) <= 0:
            raise ValueError("--extra-epochs must be a positive integer.")
        if resume_checkpoint is None:
            resume_checkpoint = latest_checkpoint
        if not resume_checkpoint.exists():
            raise FileNotFoundError(f"Resume checkpoint does not exist: {resume_checkpoint}")
        resume_payload = torch.load(resume_checkpoint, map_location="cpu", weights_only=False)
        resume_history = resume_payload.get("history", {})
        fallback_epoch = len(resume_history.get("train_total", [])) if isinstance(resume_history, dict) else 0
        current_epoch = int(resume_payload.get("current_epoch", fallback_epoch))
        train_config["epochs"] = current_epoch + int(args.extra_epochs)
        print(
            f"extra epochs = {int(args.extra_epochs)} | "
            f"resume epoch = {current_epoch} | target epochs = {train_config['epochs']}"
        )
    if resume_checkpoint is not None:
        print(f"resume checkpoint = {resume_checkpoint}")
    if args.warm_start_from is not None:
        print(f"warm-start checkpoint = {args.warm_start_from}")
    print(f"best checkpoint = {checkpoint_path}")
    print(f"latest checkpoint = {latest_checkpoint}")

    result = train_model(
        train_segments,
        val_segments,
        output_dir=args.output_dir,
        checkpoint_path=checkpoint_path,
        latest_checkpoint_path=latest_checkpoint,
        resume_checkpoint_path=resume_checkpoint,
        warm_start_checkpoint_path=args.warm_start_from,
        train_config=train_config,
        model_config=model_config,
        device=device,
    )
    print(f"checkpoint saved to: {result['checkpoint_path']}")
    print(f"latest checkpoint saved to: {result['latest_checkpoint_path']}")
    print(f"history csv: {result['history_csv']}")
    print(f"history png: {result['history_png']}")
    print(f"log-loss png: {result['history_log_png']}")
    print(f"completed epoch: {result['completed_epoch']}")
    print(f"completed optimizer steps: {result['completed_optimizer_steps']}")
    print(f"best validation loss: {result['best_val_loss']:.6f}")
    print(f"best selection score: {result['best_selection_score']:.6f} at epoch {result['best_epoch']}")
    print(f"best open-loop score: {result['best_open_loop_score']:.6f}")


if __name__ == "__main__":
    main()
