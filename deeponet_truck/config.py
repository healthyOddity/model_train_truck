from __future__ import annotations

STATE_NAMES = ["x", "y", "yaw", "vx", "vy", "r"]
CONTROL_NAMES = ["steer_sw_rad", "torque_fl", "torque_fr", "torque_rl", "torque_rr"]
HISTORY_FRAME_COUNT = 9
BRANCH_FRAME_COUNT = HISTORY_FRAME_COUNT + 1
FIXED_TIME_STEP_S = 0.02
MAX_FORCE_QUERY_TIME_S = 0.04
DENSE_STATE_TIME_FRACTIONS = [1.0 / 3.0, 2.0 / 3.0, 1.0]
RK_STAGE_TIME_FRACTIONS = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0]
FORCE_QUERY_TIME_FRACTIONS = [0.0, 1.0 / 9.0, 2.0 / 9.0, 1.0 / 3.0, 4.0 / 9.0, 2.0 / 3.0, 1.0]
BRANCH_FEATURE_NAMES = ["rear_drive_torque_sum", "front_wheel_angle_rad", "vx", "vy", "r"]
TRUNK_FEATURE_NAMES = ["query_time_s"]
FORCE_RESIDUAL_NAMES = ["delta_fx", "delta_fy", "delta_mz"]

STATE_LABELS = {
    "x": "X (m)",
    "y": "Y (m)",
    "yaw": "Yaw (deg)",
    "vx": "Vx (m/s)",
    "vy": "Vy (m/s)",
    "r": "Yaw Rate (deg/s)",
}

STATE_LOSS_WEIGHTS = {
    "x": 3.0,
    "y": 3.0,
    "yaw": 0.0,
    "vx": 4.0,
    "vy": 2.0,
    "r": 3.0,
}

TRUCK_PARAMS = {
    "m_t": 9300.0,
    "Iz_t": 48639.0,
    "L_t": 4.475,
    "a_t": 2.267,
    "Cf": 2.64e5,
    "Cr": 3.35e5,
    "wheel_radius": 0.5,
    "track_width": 1.878,
    "steering_ratio": 24.0,
    "rho": 1.225,
    "CdA_t": 0.6 * 9.7,
    "rolling_coeff": 0.013,
    "min_speed_mps": 0.5,
}

DEFAULT_MODEL_CONFIG = {
    "branch_hidden_dims": [64, 64, 64],
    "trunk_hidden_dims": [64, 64, 64],
    "latent_dim": 128,
    "dropout": 0.01,
    "force_scale_factors": [0.15, 0.15, 0.03],
}

DEFAULT_TRAIN_CONFIG = {
    "seed": 42,
    "epochs": 250,
    "batch_size": 256,
    "learning_rate": 1.0e-5,
    "lr_scheduler": "cosine",
    "min_learning_rate": 1.0e-6,
    "weight_decay": 1.0e-5,
    "gradient_clip_norm": 5.0,
    "early_stopping_patience": 50,
    "early_stopping_min_delta": 0.0,
    "max_steps": 0,
    "target_loss": 0.0,
    "target_loss_metric": "val_total",
    "val_ratio": 0.2,
    "window_size": HISTORY_FRAME_COUNT + 2,
    "window_stride": 1,
    "fixed_dt_s": FIXED_TIME_STEP_S,
    "state_loss_weight": 1.0,
    "dense_state_loss_weight": 0.1,
    "derivative_loss_weight": 0.0,
    "force_reg_weight": 2.0e-1,
    "force_smooth_weight": 5.0e-2,
    "force_reg_channel_weights": [1.0, 1.0, 3.0],
    "force_smooth_channel_weights": [1.0, 1.0, 3.0],
    "residual_gate_enabled": True,
    "residual_gate_min": 0.0,
    "residual_gate_speed_off_mps": 0.15,
    "residual_gate_speed_on_mps": 1.00,
    "residual_gate_yawrate_off_degps": 0.25,
    "residual_gate_yawrate_on_degps": 3.00,
    "residual_gate_steer_off_deg": 0.10,
    "residual_gate_steer_on_deg": 1.00,
    "residual_gate_torque_off_nm": 100.0,
    "residual_gate_torque_on_nm": 2000.0,
    "quiet_vyr_constraint_weight": 1.0e-1,
    "quiet_force_constraint_weight": 5.0e-2,
    "quiet_vyr_channel_weights": [1.0, 2.0],
    "quiet_force_channel_weights": [0.0, 1.0, 3.0],
    "open_loop_selection_mode": "macro",
    "open_loop_val_interval": 5,
    "open_loop_val_max_segments": 3,
    "open_loop_val_weight": 1.0,
}

TORCH_DTYPE = "float32"
NUMPY_DTYPE = "float32"

TIME_CANDIDATES = ["Time_s", "time_s", "Time", "T", "time"]

TRACTOR_X_CANDIDATES = ["X_t_m", "Tractor_X_m", "X_tractor_m", "TractorX_m", "X1_m", "X_m"]
TRACTOR_Y_CANDIDATES = ["Y_t_m", "Tractor_Y_m", "Y_tractor_m", "TractorY_m", "Y1_m", "Y_m"]
TRACTOR_YAW_DEG_CANDIDATES = ["Yaw_t_deg", "Tractor_Yaw_deg", "Yaw_tractor_deg", "Yaw1_deg", "Yaw_deg"]
TRACTOR_VX_CANDIDATES = ["Vx_t_mps", "Tractor_Vx_mps", "Vx_tractor_mps", "VxTractor_mps", "Vx_mps"]
TRACTOR_VY_CANDIDATES = ["Vy_t_mps", "Tractor_Vy_mps", "Vy_tractor_mps", "VyTractor_mps", "Vy_mps"]
TRACTOR_R_DEGPS_CANDIDATES = [
    "YawRate_t_degps",
    "Tractor_YawRate_degps",
    "YawRate_tractor_degps",
    "YawRate1_degps",
    "YawRate_degps",
    "Yawrate_degps",
]

STEER_SW_RAD_CANDIDATES = [
    "Steer_SW_rad",
    "SteeringWheel_rad",
    "Steering_Wheel_rad",
    "Steering_Wheel_Angle_rad",
    "steering_wheel_rad",
]
STEER_SW_DEG_CANDIDATES = [
    "Steer_SW_deg",
    "Steer_SW",
    "Steer_deg_cmd",
    "SteeringWheel_deg",
    "Steering_Wheel_deg",
    "Steering_Wheel_Angle_deg",
]
ROAD_WHEEL_RAD_CANDIDATES = ["Steer_L1_rad", "SteerRoadWheel_rad", "delta_f_rad"]
ROAD_WHEEL_DEG_CANDIDATES = ["Steer_L1", "Target_Steer_L1_deg_cmd", "Target_Steer_L1_deg", "FrontWheelAngle_deg"]
STEERING_RATIO_CANDIDATES = ["Steering_Ratio_SW_to_L1", "SteeringRatio", "Steer_Ratio_SW_to_L1"]

TORQUE_FL_CANDIDATES = ["Torque_FL_Nm_cmd", "Torque_L1_Nm_cmd", "torque_fl_nm", "wheel_torque_fl_nm"]
TORQUE_FR_CANDIDATES = ["Torque_FR_Nm_cmd", "Torque_R1_Nm_cmd", "torque_fr_nm", "wheel_torque_fr_nm"]
TORQUE_RL_CANDIDATES = ["Torque_RL_Nm_cmd", "Torque_L2_Nm_cmd", "torque_rl_nm", "wheel_torque_rl_nm"]
TORQUE_RR_CANDIDATES = ["Torque_RR_Nm_cmd", "Torque_R2_Nm_cmd", "torque_rr_nm", "wheel_torque_rr_nm"]
