from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re

import numpy as np
import pandas as pd

from .config import (
    CONTROL_NAMES,
    HISTORY_FRAME_COUNT,
    ROAD_WHEEL_DEG_CANDIDATES,
    ROAD_WHEEL_RAD_CANDIDATES,
    STEERING_RATIO_CANDIDATES,
    STEER_SW_DEG_CANDIDATES,
    STEER_SW_RAD_CANDIDATES,
    STATE_NAMES,
    TIME_CANDIDATES,
    TORQUE_FL_CANDIDATES,
    TORQUE_FR_CANDIDATES,
    TORQUE_RL_CANDIDATES,
    TORQUE_RR_CANDIDATES,
    TRACTOR_R_DEGPS_CANDIDATES,
    TRACTOR_VX_CANDIDATES,
    TRACTOR_VY_CANDIDATES,
    TRACTOR_X_CANDIDATES,
    TRACTOR_YAW_DEG_CANDIDATES,
    TRACTOR_Y_CANDIDATES,
    TRUCK_PARAMS,
)


@dataclass
class SegmentData:
    csv_path: Path
    segment_name: str
    condition: str
    time: np.ndarray
    states: np.ndarray
    next_states: np.ndarray
    controls: np.ndarray
    dt_values: np.ndarray
    initial_state: np.ndarray
    real_rollout: np.ndarray
    control_sequence: np.ndarray
    plot_dir: Path


def normalize_condition_text(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")


def infer_condition_from_path(csv_path: Path) -> str:
    tokens = [normalize_condition_text(part) for part in csv_path.parts]
    joined = "_".join(token for token in tokens if token)

    if "stop_and_start" in joined or "stop_start" in joined:
        return "stop_and_start"
    if "lanechange" in joined or "lane_change" in joined:
        return "lanechange"
    for condition in ("standstill", "straight", "turn"):
        if re.search(rf"(^|_){re.escape(condition)}(_|$)", joined):
            return condition
    return "unknown"


def find_first_existing_column(frame: pd.DataFrame, candidates: list[str]) -> str | None:
    for candidate in candidates:
        if candidate in frame.columns:
            return candidate
    lower_map = {column.lower(): column for column in frame.columns}
    for candidate in candidates:
        mapped = lower_map.get(candidate.lower())
        if mapped is not None:
            return mapped
    return None


def require_column(frame: pd.DataFrame, candidates: list[str], field_name: str, csv_path: Path) -> str:
    column = find_first_existing_column(frame, candidates)
    if column is None:
        raise ValueError(f"Missing {field_name} in {csv_path}. Candidates: {candidates}")
    return column


def read_float_column(frame: pd.DataFrame, candidates: list[str], field_name: str, csv_path: Path) -> np.ndarray:
    column = require_column(frame, candidates, field_name, csv_path)
    return frame[column].to_numpy(dtype=np.float32)


def resolve_steering_wheel_angle_rad(frame: pd.DataFrame, csv_path: Path) -> np.ndarray:
    steering_ratio = float(TRUCK_PARAMS["steering_ratio"])
    ratio_column = find_first_existing_column(frame, STEERING_RATIO_CANDIDATES)
    if ratio_column is not None:
        ratio_values = frame[ratio_column].astype(float).to_numpy()
        finite_ratio = ratio_values[np.isfinite(ratio_values) & (np.abs(ratio_values) > 1.0e-6)]
        if finite_ratio.size > 0:
            steering_ratio = float(np.median(finite_ratio))

    rad_column = find_first_existing_column(frame, STEER_SW_RAD_CANDIDATES)
    if rad_column is not None:
        return frame[rad_column].to_numpy(dtype=np.float32)

    deg_column = find_first_existing_column(frame, STEER_SW_DEG_CANDIDATES)
    if deg_column is not None:
        return np.deg2rad(frame[deg_column].to_numpy(dtype=np.float32)).astype(np.float32)

    road_rad_column = find_first_existing_column(frame, ROAD_WHEEL_RAD_CANDIDATES)
    if road_rad_column is not None:
        return (frame[road_rad_column].to_numpy(dtype=np.float32) * steering_ratio).astype(np.float32)

    road_deg_column = find_first_existing_column(frame, ROAD_WHEEL_DEG_CANDIDATES)
    if road_deg_column is not None:
        road_deg = frame[road_deg_column].to_numpy(dtype=np.float32)
        return np.deg2rad(road_deg * steering_ratio).astype(np.float32)

    raise ValueError(f"Missing steering angle columns in {csv_path}")


def discover_segment_csvs(input_path: Path) -> list[Path]:
    if input_path.is_file():
        return [input_path]
    if not input_path.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_path}")

    csv_paths: list[Path] = []
    for csv_path in input_path.rglob("*.csv"):
        name = csv_path.name.lower()
        if name == "control_and_trajectory.csv":
            csv_paths.append(csv_path)
            continue
        if "_train" in name:
            csv_paths.append(csv_path)
    csv_paths = sorted(set(csv_paths), key=lambda item: str(item).lower())
    if not csv_paths:
        raise FileNotFoundError(f"No segment csv files found under {input_path}")
    return csv_paths


def load_no_trailer_segment(csv_path: Path) -> SegmentData:
    frame = pd.read_csv(csv_path)

    time = read_float_column(frame, TIME_CANDIDATES, "time", csv_path).astype(np.float64)
    if time.size < 2:
        raise ValueError(f"Not enough rows in {csv_path}")

    x = read_float_column(frame, TRACTOR_X_CANDIDATES, "tractor x", csv_path)
    y = read_float_column(frame, TRACTOR_Y_CANDIDATES, "tractor y", csv_path)
    yaw = np.deg2rad(read_float_column(frame, TRACTOR_YAW_DEG_CANDIDATES, "tractor yaw", csv_path)).astype(np.float32)
    vx = read_float_column(frame, TRACTOR_VX_CANDIDATES, "tractor vx", csv_path)
    vy = read_float_column(frame, TRACTOR_VY_CANDIDATES, "tractor vy", csv_path)
    r = np.deg2rad(read_float_column(frame, TRACTOR_R_DEGPS_CANDIDATES, "tractor yaw rate", csv_path)).astype(np.float32)

    steer_sw_rad = resolve_steering_wheel_angle_rad(frame, csv_path)
    torque_fl = read_float_column(frame, TORQUE_FL_CANDIDATES, "front-left torque", csv_path)
    torque_fr = read_float_column(frame, TORQUE_FR_CANDIDATES, "front-right torque", csv_path)
    torque_rl = read_float_column(frame, TORQUE_RL_CANDIDATES, "rear-left torque", csv_path)
    torque_rr = read_float_column(frame, TORQUE_RR_CANDIDATES, "rear-right torque", csv_path)

    states = np.column_stack([x, y, yaw, vx, vy, r]).astype(np.float32)
    controls = np.column_stack([steer_sw_rad, torque_fl, torque_fr, torque_rl, torque_rr]).astype(np.float32)

    dt_values = np.diff(time)
    positive_dt = dt_values[dt_values > 0.0]
    fallback_dt = float(np.median(positive_dt)) if positive_dt.size > 0 else 0.02
    dt_values = np.where(dt_values > 0.0, dt_values, fallback_dt).astype(np.float32)

    return SegmentData(
        csv_path=csv_path,
        segment_name=csv_path.stem,
        condition=infer_condition_from_path(csv_path),
        time=time.astype(np.float32),
        states=states[:-1].copy(),
        next_states=states[1:].copy(),
        controls=controls[:-1].copy(),
        dt_values=dt_values.copy(),
        initial_state=states[0].copy(),
        real_rollout=states.copy(),
        control_sequence=controls[:-1].copy(),
        plot_dir=csv_path.parent / "pi_deeponet_outputs",
    )


def slice_segment(segment: SegmentData, start_step: int, end_step: int, suffix: str) -> SegmentData:
    states = segment.real_rollout[start_step : end_step + 1].copy()
    time = segment.time[start_step : end_step + 1].copy()
    controls = segment.control_sequence[start_step:end_step].copy()
    dt_values = segment.dt_values[start_step:end_step].copy()
    return SegmentData(
        csv_path=segment.csv_path,
        segment_name=f"{segment.segment_name}_{suffix}",
        condition=segment.condition,
        time=time,
        states=states[:-1].copy(),
        next_states=states[1:].copy(),
        controls=controls.copy(),
        dt_values=dt_values.copy(),
        initial_state=states[0].copy(),
        real_rollout=states.copy(),
        control_sequence=controls.copy(),
        plot_dir=segment.plot_dir,
    )


def split_single_segment_for_train_val(segment: SegmentData, val_ratio: float) -> tuple[list[SegmentData], list[SegmentData]]:
    transition_count = int(segment.control_sequence.shape[0])
    min_transitions_per_split = HISTORY_FRAME_COUNT + 1
    if transition_count < 2 * min_transitions_per_split:
        raise ValueError("Single segment is too short to split into train/val windows.")
    val_count = max(min_transitions_per_split, int(round(transition_count * val_ratio)))
    val_count = min(val_count, transition_count - min_transitions_per_split)
    split_index = transition_count - val_count
    train_seg = slice_segment(segment, 0, split_index, "train")
    val_seg = slice_segment(segment, split_index, transition_count, "val")
    return [train_seg], [val_seg]


def build_train_val_by_segments(
    segments: list[SegmentData],
    val_ratio: float,
    seed: int,
) -> tuple[list[SegmentData], list[SegmentData]]:
    if len(segments) == 1:
        return split_single_segment_for_train_val(segments[0], val_ratio)

    rng = np.random.default_rng(seed)
    groups: dict[str, list[int]] = {}
    for index, segment in enumerate(segments):
        groups.setdefault(segment.condition, []).append(index)

    train_indices: list[int] = []
    val_indices: list[int] = []
    for indices in groups.values():
        shuffled = np.asarray(indices, dtype=np.int64)
        rng.shuffle(shuffled)
        if shuffled.size <= 1:
            train_indices.extend(shuffled.tolist())
            continue
        group_val_count = max(1, int(round(float(shuffled.size) * float(val_ratio))))
        group_val_count = min(group_val_count, int(shuffled.size) - 1)
        val_indices.extend(shuffled[:group_val_count].tolist())
        train_indices.extend(shuffled[group_val_count:].tolist())

    if not train_indices or not val_indices:
        indices = np.arange(len(segments))
        rng.shuffle(indices)
        val_count = max(1, int(round(len(segments) * val_ratio)))
        val_count = min(val_count, len(segments) - 1)
        val_indices = indices[:val_count].tolist()
        train_indices = indices[val_count:].tolist()

    train_segments = [segments[index] for index in sorted(train_indices)]
    val_segments = [segments[index] for index in sorted(val_indices)]
    return train_segments, val_segments
