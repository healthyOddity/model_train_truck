# model_train_truck

新版单车卡车车辆模型训练仓库。当前主线训练的是一个“机理模型 + MLP 残差补偿网络”的混合动力学模型：先用显式车辆动力学方程给出名义状态推进，再由神经网络预测额外的纵向力、侧向力和横摆力矩残差，用这些残差补偿机理模型不能覆盖的数据误差。

## 目录概览

```text
model_train_truck/
├── train.py                    # 主训练入口：history-force PI-DeepONet 残差力模型
├── train_adv_tc_unet.py         # 可选进阶入口：对抗训练的 time-conditioned temporal U-Net
├── infer_adv_tc_unet.py         # TC-UNet 模型推理入口
├── deeponet_truck/
│   ├── config.py                # 状态、控制量、特征名、车辆参数、默认训练参数
│   ├── data.py                  # CSV 发现、字段适配、SegmentData 构造
│   ├── dynamics.py              # base 机理模型 NominalTruckDynamics
│   ├── model.py                 # MLP/DeepONet 残差力网络
│   └── training.py              # 窗口构造、损失、训练循环、checkpoint 保存
└── results/                     # 已有训练权重示例
```

日常使用优先看 `train.py`、`deeponet_truck/config.py`、`deeponet_truck/dynamics.py`、`deeponet_truck/model.py` 和 `deeponet_truck/training.py`。

## 数据输入

训练入口接收一个 CSV 文件，或一个包含训练 CSV 的目录：

```powershell
python train.py `
  --input-path <csv_or_segment_directory> `
  --output-dir outputs/training `
  --checkpoint checkpoints/best_pi_deeponet_no_trailer_truck.pth
```

目录模式下会递归寻找：

- `control_and_trajectory.csv`
- 文件名包含 `_train` 的 `.csv`

每个 CSV 会被读成一个 `SegmentData`。代码支持多组候选列名，核心物理量如下。

| 类别 | 内部变量 | 含义 | 单位/约定 |
| --- | --- | --- | --- |
| 时间 | `time` | 时间戳 | s |
| 状态 | `x` | 牵引车全局 X 坐标 | m |
| 状态 | `y` | 牵引车全局 Y 坐标 | m |
| 状态 | `yaw` | 牵引车航向角 | rad，CSV 中通常按 deg 读入后转换 |
| 状态 | `vx` | 车体纵向速度 | m/s |
| 状态 | `vy` | 车体侧向速度 | m/s |
| 状态 | `r` | 横摆角速度 | rad/s，CSV 中通常按 deg/s 读入后转换 |
| 控制 | `steer_sw_rad` | 方向盘转角 | rad |
| 控制 | `torque_fl` | 左前轮扭矩 | Nm |
| 控制 | `torque_fr` | 右前轮扭矩 | Nm |
| 控制 | `torque_rl` | 左后轮扭矩 | Nm |
| 控制 | `torque_rr` | 右后轮扭矩 | Nm |

若 CSV 只有前轮转角而没有方向盘转角，`data.py` 会按 `steering_ratio` 换算成方向盘转角。默认转向传动比在 `TRUCK_PARAMS["steering_ratio"]` 中配置，也可以训练时用 `--steering-ratio` 覆盖。

## 模型输入和输出

训练样本按固定窗口构造。默认 `window_size=11`、`window_stride=1`、`fixed_dt_s=0.02`。

一个样本包含：

- 9 行历史状态和控制；
- 第 10 行当前状态和当前控制；
- 第 11 行下一状态，作为监督标签。

### 机理模型输入/输出

`NominalTruckDynamics` 的单步输入为：

- 当前状态 `state = [x, y, yaw, vx, vy, r]`；
- 当前控制 `control = [steer_sw_rad, torque_fl, torque_fr, torque_rl, torque_rr]`；
- 时间步长 `dt`；
- 可选残差 `force_residual = [delta_fx, delta_fy, delta_mz]`。

输出为：

- 下一时刻状态 `[x, y, yaw, vx, vy, r]`；
- 当前状态导数 `[dx, dy, dyaw, dvx, dvy, dr]`。

### MLP 残差网络输入/输出

主线模型类是 `PhysicsInformedDeepONet`。它不是直接预测下一状态，而是预测机理模型中的补偿力和力矩。

网络输入分为 branch 和 trunk 两部分：

| 输入 | shape | 特征 | 说明 |
| --- | --- | --- | --- |
| `branch_inputs` | `[batch, 10, 5]` | `rear_drive_torque_sum`, `front_wheel_angle_rad`, `vx`, `vy`, `r` | 9 行历史 + 当前行；当前控制也拼进 branch |
| `trunk_inputs` | `[batch, 7, 1]` | `query_time_s` | 一个 0.02 s 步长内的残差力查询时间 |

`rear_drive_torque_sum = torque_rl + torque_rr`，`front_wheel_angle_rad = steer_sw_rad / steering_ratio`。

默认残差查询时间为：

```text
[0, 1/9, 2/9, 1/3, 4/9, 2/3, 1] * dt
```

网络输出：

```text
force_residual = [delta_fx, delta_fy, delta_mz]
```

shape 为 `[batch, 7, 3]`，分别表示多个查询时间上的纵向力残差、侧向力残差和横摆力矩残差。训练时这些残差会被映射到 RK 子步积分所需的位置，再送入机理模型做状态推进。

## 车辆模型结构

### 1. Base 机理模型

`deeponet_truck/dynamics.py` 中的 `NominalTruckDynamics` 是单车卡车 3 自由度平面动力学模型，状态为：

```text
[x, y, yaw, vx, vy, r]
```

主要计算过程：

1. 将方向盘转角换算为前轮转角 `delta_f = steer_sw_rad / steering_ratio`。
2. 根据 `vx, vy, r` 计算前后轮侧偏角 `alpha_f, alpha_r`。
3. 用线性侧偏刚度计算轮胎侧向力 `fyf = Cf * alpha_f`、`fyr = Cr * alpha_r`。
4. 将四轮扭矩除以轮胎半径得到纵向轮端力。
5. 加入空气阻力、滚阻，以及神经网络输出的 `delta_fx, delta_fy, delta_mz`。
6. 计算 `dvx, dvy, dr`，并用车体速度投影得到全局 `dx, dy`。
7. 用 RK4 做一步积分，得到下一状态。

车辆参数在 `deeponet_truck/config.py` 的 `TRUCK_PARAMS` 中维护，包括质量、转动惯量、轴距、质心位置、侧偏刚度、轮胎半径、轮距、转向传动比、风阻和滚阻等。

### 2. MLP 残差补偿网络

`deeponet_truck/model.py` 中的 `PhysicsInformedDeepONet` 由两个 MLP 子网络组成：

- `branch_net`：输入 10 帧历史/当前特征，展平成 `10 * 5 = 50` 维；
- `trunk_net`：输入查询时间 `query_time_s`，每个查询点 1 维；
- `force_heads`：三个线性头，分别输出 `delta_fx`、`delta_fy`、`delta_mz`。

默认结构来自 `DEFAULT_MODEL_CONFIG`：

```text
branch_net: Linear(50, 64) -> LeakyReLU -> Dropout(0.01)
          -> Linear(64, 64) -> LeakyReLU -> Dropout(0.01)
          -> Linear(64, 64) -> LeakyReLU -> Dropout(0.01)
          -> Linear(64, 128)

trunk_net:  Linear(1, 64) -> LeakyReLU -> Dropout(0.01)
          -> Linear(64, 64) -> LeakyReLU -> Dropout(0.01)
          -> Linear(64, 64) -> LeakyReLU -> Dropout(0.01)
          -> Linear(64, 128)

force_heads:
  fx: Linear(128, 1)
  fy: Linear(128, 1)
  mz: Linear(128, 1)
```

branch 和 trunk 的 latent code 做逐元素相乘，得到共享隐变量，再分别经过三个 force head。最终输出经过 `tanh` 和物理尺度限制：

```text
delta_fx 限幅 = force_scale_factors[0] * m * g
delta_fy 限幅 = force_scale_factors[1] * m * g
delta_mz 限幅 = force_scale_factors[2] * m * g * wheelbase
```

默认 `force_scale_factors = [0.15, 0.15, 0.03]`。三个 force head 初始化为 0，因此训练初始时模型等价于纯 base 机理模型，随后逐步学习残差补偿。

## 训练原理

训练目标不是让网络自由拟合状态，而是让网络预测的残差力经过机理模型积分后，使预测轨迹接近真实轨迹。

主流程如下：

1. 从 CSV 中读取状态和控制，切成 11 行窗口。
2. 用 base 机理模型从当前状态和当前控制推出名义下一状态。
3. MLP 根据历史运动、当前控制和查询时间预测 `[delta_fx, delta_fy, delta_mz]`。
4. 将残差力插入 `NominalTruckDynamics`，用 RK 子步积分得到预测的下一状态和中间 dense state。
5. 与真实下一状态、插值得到的 dense state 对齐计算损失。
6. 通过反向传播同时穿过 MLP 和可微分的机理积分过程，更新 MLP 参数。

总损失主要由以下项组成：

| 损失项 | 含义 |
| --- | --- |
| `state_loss` | 下一状态和真实状态的加权误差 |
| `dense_state_loss` | 一个时间步内部 dense 状态的加权误差 |
| `derivative_loss` | 状态导数误差，默认权重为 0 |
| `force_reg` | 残差力/力矩幅值正则，防止补偿过大 |
| `force_smooth` | 相邻查询时间残差平滑正则 |
| `quiet_vyr_constraint` | 低侧向激励场景下约束 `vy/r` 误差 |
| `quiet_force_constraint` | 低侧向激励场景下约束 `Fy/Mz` 残差 |

默认状态损失权重在 `STATE_LOSS_WEIGHTS` 中配置：`x=3, y=3, yaw=0, vx=4, vy=2, r=3`。这意味着当前训练更关注位置、速度和横摆角速度，默认不直接惩罚航向角误差。

训练还包含一个 residual gate：低车速、低横摆角速度、小前轮角、小驱动扭矩时，会压低残差输出，让模型在低激励或近静止场景下更接近机理模型，减少神经网络凭空补偿。

## 常用训练命令

基础训练：

```powershell
cd C:\Users\huangjiangyu\Desktop\hirain\L4\train_file\model_train_truck

python train.py `
  --input-path <csv_or_segment_directory> `
  --output-dir outputs\training\run_001 `
  --checkpoint checkpoints\best_pi_deeponet_no_trailer_truck.pth
```

使用独立验证集：

```powershell
python train.py `
  --input-path <train_segment_directory> `
  --val-input-path <val_segment_directory> `
  --output-dir outputs\training\run_001 `
  --checkpoint checkpoints\best_pi_deeponet_no_trailer_truck.pth
```

从 latest checkpoint 继续训练：

```powershell
python train.py `
  --input-path <csv_or_segment_directory> `
  --checkpoint checkpoints\best_pi_deeponet_no_trailer_truck.pth `
  --resume
```

追加训练若干 epoch：

```powershell
python train.py `
  --input-path <csv_or_segment_directory> `
  --checkpoint checkpoints\best_pi_deeponet_no_trailer_truck.pth `
  --extra-epochs 50
```

只加载模型权重做 fresh fine-tune：

```powershell
python train.py `
  --input-path <csv_or_segment_directory> `
  --warm-start-from checkpoints\best_pi_deeponet_no_trailer_truck.pth `
  --checkpoint checkpoints\best_pi_deeponet_finetune.pth
```

## 主要参数

| 参数 | 默认值 | 说明 |
| --- | --- | --- |
| `--epochs` | `250` | 最大训练 epoch 数 |
| `--batch-size` | `256` | batch size |
| `--learning-rate` | `1e-5` | AdamW 学习率 |
| `--lr-scheduler` | `cosine` | 学习率调度，可设为 `none` |
| `--window-size` | `11` | 固定 11，不建议改 |
| `--window-stride` | `1` | 固定 1，不建议改 |
| `--fixed-dt-s` | `0.02` | 固定采样周期 |
| `--steering-ratio` | `24.0` | 方向盘到前轮转角传动比 |
| `--latent-dim` | `128` | branch/trunk latent 维度 |
| `--branch-hidden` | `64 64 64` | branch MLP 隐层 |
| `--trunk-hidden` | `64 64 64` | trunk MLP 隐层 |
| `--force-scale-factors` | `0.15 0.15 0.03` | 残差力/力矩物理限幅系数 |
| `--dense-state-loss-weight` | `0.1` | dense 状态监督权重 |
| `--disable-residual-gate` | 关闭项 | 禁用低激励 residual gate |
| `--open-loop-val-interval` | `5` | 每 N 个 epoch 做一次 open-loop 验证选择 |

## 训练产物

训练完成后会输出：

- `checkpoint`：最佳模型 checkpoint；
- `latest_checkpoint`：最新训练状态 checkpoint，用于 resume；
- `training_history.csv`：每个 epoch 的训练/验证损失和状态 RMSE；
- `training_history.png`：损失与验证 RMSE 曲线；
- `training_history_log_loss.png`：log loss 曲线。

checkpoint 中保存了：

- `state_dict`；
- `model_config`、`train_config`；
- `truck_params`；
- branch/trunk 特征名；
- branch/trunk 归一化上下文；
- loss 归一化上下文；
- best validation loss、best selection score、open-loop score 等训练指标。

推理或部署时必须同时使用 checkpoint 内保存的特征名、归一化上下文和车辆参数，不能只拿 `state_dict` 单独加载。

## 可选：对抗 TC-UNet 入口

`train_adv_tc_unet.py` 训练的是同一物理残差思想下的进阶网络：用 temporal U-Net 编码 branch 时间序列，并加入 motion sequence discriminator 做对抗损失。它适合在基础 MLP/DeepONet 模型已经跑通后探索更强的短时序列表达能力。

如果当前目标是理解“输入、输出、MLP 网络结构、训练原理”，应优先以 `train.py` 的 `PhysicsInformedDeepONet` 为主线。
