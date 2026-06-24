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

from deeponet_truck.adv_tc_unet import AdvTCUNetForceOperator, build_force_scale
from deeponet_truck.config import BRANCH_FEATURE_NAMES, STATE_LABELS, STATE_NAMES, TRUNK_FEATURE_NAMES
from deeponet_truck.data import discover_segment_csvs, load_no_trailer_segment
from deeponet_truck.dynamics import NominalTruckDynamics, wrap_angle_error_np
from deeponet_truck.training import evaluate_open_loop_on_segment


CHECKPOINT_MODEL_TYPE = "adv_tc_unet_no_trailer_truck_history_force"
CHECKPOINT_CANDIDATES = [
    "best_adv_tc_unet_no_trailer_truck.pth",
    "best_adv_tc_unet_no_trailer_truck_latest.pth",
    "checkpoints/best_adv_tc_unet_no_trailer_truck.pth",
    "checkpoints/best_adv_tc_unet_no_trailer_truck_latest.pth",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run open-loop inference with the adversarial TC-UNet residual-force truck model.",
    )
    parser.add_argument("--input-path", type=Path, required=True, help="CSV file or directory containing eval segments.")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("checkpoints") / "best_adv_tc_unet_no_trailer_truck.pth",
        help="Checkpoint produced by train_adv_tc_unet.py.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs") / "adv_tc_unet_inference")
    parser.add_argument("--summary-csv", type=Path, default=None, help="Optional aggregated summary CSV path.")
    return parser.parse_args()


def resolve_checkpoint_path(path: Path) -> Path:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")
    if path.is_file():
        return path
    for relative_name in CHECKPOINT_CANDIDATES:
        candidate = path / relative_name
        if candidate.exists():
            return candidate
    pth_files = sorted(path.rglob("*.pth"), key=lambda item: item.stat().st_mtime, reverse=True)
    if pth_files:
        return pth_files[0]
    raise FileNotFoundError(f"No .pth checkpoint found under {path}")


def build_model_from_payload(payload: dict[str, object]) -> AdvTCUNetForceOperator:
    model_config = payload["model_config"]
    if not isinstance(model_config, dict):
        raise TypeError("Checkpoint model_config must be a dict.")
    force_scale_factors = [float(value) for value in model_config["force_scale_factors"]]
    return AdvTCUNetForceOperator(
        branch_input_dim=len(BRANCH_FEATURE_NAMES),
        trunk_input_dim=len(TRUNK_FEATURE_NAMES),
        force_scale=build_force_scale(force_scale_factors),
        base_channels=int(model_config["base_channels"]),
        levels=int(model_config["levels"]),
        kernel_size=int(model_config["kernel_size"]),
        query_hidden_dim=int(model_config["query_hidden_dim"]),
        dropout=float(model_config["dropout"]),
    )


def load_adv_checkpoint(checkpoint_path: Path, device: torch.device) -> tuple[AdvTCUNetForceOperator, dict[str, object], Path]:
    resolved = resolve_checkpoint_path(checkpoint_path)
    payload = torch.load(resolved, map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported checkpoint payload type: {type(payload)!r}")
    if payload.get("model_type") != CHECKPOINT_MODEL_TYPE:
        raise ValueError(
            f"Checkpoint model_type={payload.get('model_type')!r} is not {CHECKPOINT_MODEL_TYPE!r}. "
            "Use a checkpoint produced by train_adv_tc_unet.py."
        )
    model = build_model_from_payload(payload).to(device)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload, resolved


def compute_rmse_row(segment, nominal_rollout: np.ndarray, corrected_rollout: np.ndarray) -> dict[str, float | str]:
    row: dict[str, float | str] = {
        "segment_name": segment.segment_name,
        "condition": segment.condition,
        "csv_path": str(segment.csv_path),
        "sample_count": int(segment.real_rollout.shape[0]),
    }
    for index, name in enumerate(STATE_NAMES):
        if name == "yaw":
            nominal_error = np.rad2deg(wrap_angle_error_np(nominal_rollout[:, index] - segment.real_rollout[:, index]))
            model_error = np.rad2deg(wrap_angle_error_np(corrected_rollout[:, index] - segment.real_rollout[:, index]))
        elif name == "r":
            nominal_error = np.rad2deg(nominal_rollout[:, index] - segment.real_rollout[:, index])
            model_error = np.rad2deg(corrected_rollout[:, index] - segment.real_rollout[:, index])
        else:
            nominal_error = nominal_rollout[:, index] - segment.real_rollout[:, index]
            model_error = corrected_rollout[:, index] - segment.real_rollout[:, index]
        nominal_rmse = float(np.sqrt(np.mean(nominal_error.astype(np.float64) ** 2)))
        model_rmse = float(np.sqrt(np.mean(model_error.astype(np.float64) ** 2)))
        row[f"nominal_rmse_{name}"] = nominal_rmse
        row[f"adv_tc_unet_rmse_{name}"] = model_rmse
        if nominal_rmse > 1.0e-12:
            row[f"adv_tc_unet_improvement_{name}"] = (nominal_rmse - model_rmse) / nominal_rmse
        else:
            row[f"adv_tc_unet_improvement_{name}"] = float("nan")
    return row


def compute_state_error_series(predicted_states: np.ndarray, reference_states: np.ndarray, state_name: str) -> np.ndarray:
    index = STATE_NAMES.index(state_name)
    if state_name == "yaw":
        return np.rad2deg(wrap_angle_error_np(predicted_states[:, index] - reference_states[:, index]))
    if state_name == "r":
        return np.rad2deg(predicted_states[:, index] - reference_states[:, index])
    return predicted_states[:, index] - reference_states[:, index]


def export_adv_open_loop_csv(output_path: Path, segment, nominal_rollout: np.ndarray, corrected_rollout: np.ndarray) -> None:
    rows: dict[str, np.ndarray] = {"time_s": segment.time.astype(np.float32)}
    for index, name in enumerate(STATE_NAMES):
        rows[f"real_{name}"] = segment.real_rollout[:, index].astype(np.float32)
        rows[f"nominal_{name}"] = nominal_rollout[:, index].astype(np.float32)
        rows[f"adv_tc_unet_{name}"] = corrected_rollout[:, index].astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False, encoding="utf-8-sig")


def plot_adv_open_loop_trajectory(
    output_path: Path,
    segment,
    nominal_rollout: np.ndarray,
    corrected_rollout: np.ndarray,
) -> None:
    fig, axis = plt.subplots(figsize=(8, 7))
    axis.plot(segment.real_rollout[:, 0], segment.real_rollout[:, 1], label="Real", linewidth=2.0)
    axis.plot(nominal_rollout[:, 0], nominal_rollout[:, 1], label="Nominal", linewidth=1.5)
    axis.plot(corrected_rollout[:, 0], corrected_rollout[:, 1], label="Adv TC-UNet", linewidth=1.8)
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


def plot_adv_open_loop_state_errors(
    output_path: Path,
    segment,
    nominal_rollout: np.ndarray,
    corrected_rollout: np.ndarray,
) -> None:
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), sharex=True)
    for axis, name in zip(axes.ravel(), STATE_NAMES, strict=False):
        axis.plot(segment.time, compute_state_error_series(nominal_rollout, segment.real_rollout, name), label="Nominal", linewidth=1.2)
        axis.plot(
            segment.time,
            compute_state_error_series(corrected_rollout, segment.real_rollout, name),
            label="Adv TC-UNet",
            linewidth=1.6,
        )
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


def export_adv_rmse_text(output_path: Path, segment, corrected_rollout: np.ndarray) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        handle.write(f"Segment: {segment.segment_name}\n")
        handle.write(f"CSV: {segment.csv_path}\n\n")
        handle.write("Adv TC-UNet open-loop RMSE:\n")
        for name in STATE_NAMES:
            error = compute_state_error_series(corrected_rollout, segment.real_rollout, name)
            handle.write(f"  {name:<4} = {float(np.sqrt(np.mean(error ** 2))):.6f}\n")


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, payload, checkpoint_path = load_adv_checkpoint(args.checkpoint, device)
    dynamics = NominalTruckDynamics(payload["truck_params"]).to(device)
    dynamics.eval()
    print(f"device = {device}")
    print(f"checkpoint = {checkpoint_path}")

    csv_paths = discover_segment_csvs(args.input_path)
    if not csv_paths:
        raise RuntimeError("No inference csv files found.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    summary_rows: list[dict[str, float | str]] = []
    for csv_path in csv_paths:
        segment = load_no_trailer_segment(csv_path)
        nominal_rollout, corrected_rollout = evaluate_open_loop_on_segment(dynamics, model, payload, segment, device)
        segment_dir = args.output_dir / segment.segment_name
        export_adv_open_loop_csv(segment_dir / "open_loop_results.csv", segment, nominal_rollout, corrected_rollout)
        plot_adv_open_loop_trajectory(segment_dir / "trajectory.png", segment, nominal_rollout, corrected_rollout)
        plot_adv_open_loop_state_errors(segment_dir / "state_errors.png", segment, nominal_rollout, corrected_rollout)
        export_adv_rmse_text(segment_dir / "rmse.txt", segment, corrected_rollout)

        row = compute_rmse_row(segment, nominal_rollout, corrected_rollout)
        row["output_dir"] = str(segment_dir)
        row["checkpoint"] = str(checkpoint_path)
        summary_rows.append(row)
        print(
            f"{segment.segment_name}: "
            f"x={row['adv_tc_unet_rmse_x']:.4f}, y={row['adv_tc_unet_rmse_y']:.4f}, "
            f"yaw_deg={row['adv_tc_unet_rmse_yaw']:.4f}, r_degps={row['adv_tc_unet_rmse_r']:.4f}"
        )

    summary_csv = args.summary_csv if args.summary_csv is not None else args.output_dir / "adv_tc_unet_summary.csv"
    summary_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summary_rows).to_csv(summary_csv, index=False, encoding="utf-8-sig")
    print(f"summary csv: {summary_csv}")


if __name__ == "__main__":
    main()
