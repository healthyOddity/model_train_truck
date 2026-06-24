from __future__ import annotations

from .config import CONTROL_NAMES, STATE_LABELS, STATE_LOSS_WEIGHTS, STATE_NAMES, TRUCK_PARAMS


def build_point_branch_feature_names(max_row_gap: int) -> list[str]:
    safe_gap = max(int(max_row_gap), 1)
    feature_names = ["vx", "vy", "r"]
    for control_node_index in range(safe_gap + 1):
        for control_name in CONTROL_NAMES:
            feature_names.append(f"{control_name}_node_{control_node_index}")
    for dt_index in range(safe_gap):
        feature_names.append(f"substep_dt_s_{dt_index}")
    return feature_names


POINT_BRANCH_FEATURE_NAMES = build_point_branch_feature_names(1)
POINT_TRUNK_FEATURE_NAMES = ["query_time_s"]
POINT_FORCE_RESIDUAL_NAMES = ["delta_fx", "delta_fy", "delta_mz"]
POINT_VELOCITY_STATE_NAMES = ["vx", "vy", "r"]
POINT_INTEGRATION_QUERY_TAU = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]

POINT_VELOCITY_LOSS_WEIGHTS = {
    name: STATE_LOSS_WEIGHTS[name] for name in POINT_VELOCITY_STATE_NAMES
}

DEFAULT_POINT_RESIDUAL_MODEL_CONFIG = {
    "branch_hidden_dims": [128, 128, 128],
    "trunk_hidden_dims": [128, 128, 128],
    "latent_dim": 96,
    "dropout": 0.01,
}

DEFAULT_POINT_RESIDUAL_TRAIN_CONFIG = {
    "seed": 10,
    "epochs": 250,
    "batch_size": 32,
    "learning_rate": 5.0e-4,
    "min_learning_rate": 1.0e-5,
    "weight_decay": 1.0e-5,
    "gradient_clip_norm": 5.0,
    "val_ratio": 0.2,
    "window_size": 1,
    "window_stride": 1,
    "max_row_gap": 5,
    "velocity_loss_weight": 1.0,
    "force_reg_weight": 1.0e-2,
    "force_smooth_weight": 2.0e-2,
}

POINT_METADATA = {
    "branch_feature_names": POINT_BRANCH_FEATURE_NAMES,
    "trunk_feature_names": POINT_TRUNK_FEATURE_NAMES,
    "force_residual_names": POINT_FORCE_RESIDUAL_NAMES,
    "velocity_state_names": POINT_VELOCITY_STATE_NAMES,
    "integration_query_tau": POINT_INTEGRATION_QUERY_TAU,
}

__all__ = [
    "CONTROL_NAMES",
    "DEFAULT_POINT_RESIDUAL_MODEL_CONFIG",
    "DEFAULT_POINT_RESIDUAL_TRAIN_CONFIG",
    "POINT_BRANCH_FEATURE_NAMES",
    "POINT_FORCE_RESIDUAL_NAMES",
    "POINT_INTEGRATION_QUERY_TAU",
    "POINT_METADATA",
    "POINT_TRUNK_FEATURE_NAMES",
    "POINT_VELOCITY_LOSS_WEIGHTS",
    "POINT_VELOCITY_STATE_NAMES",
    "STATE_LABELS",
    "STATE_NAMES",
    "TRUCK_PARAMS",
    "build_point_branch_feature_names",
]
