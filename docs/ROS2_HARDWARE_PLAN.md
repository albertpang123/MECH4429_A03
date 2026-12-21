# ROS 2 真机链路方案（仿真优先） — Ubuntu 侧执行指南

**日期：** 2026-12-19（2026-12-21 更新：补充模型文件 / 部署说明、真机先用固件 PID 的 B0 阶段、阶段 B 拆分、里程碑调整）
**目标读者：** 在 Ubuntu 22.04 上协助搭建 ROS 2 链路的 agent / 开发者
**对应任务：** 2026-12-17 组会后导师第 1 条——"打通 ROS 真机操作；ROS 起数据通信作用，连接传感器、策略程序和飞控接口；后续真机实验前**先在仿真里验证 ROS 接口**"。

---

## 1. 总目标与阶段

把当前"进程内 Python 闭环"（`envs/gpd_env.py` 直接调 `model.predict`）拆成 ROS 2 的数据链路，先在**仿真**里跑通，再换到真机：

```text
阶段 A（本次，Ubuntu，仿真）
  仿真状态 / (以后)Vicon pose  --/a03/state-->  policy_node  --/a03/motor_cmd-->  仿真物理 (sim_bridge)
                                                       ↑                               │
                                                       └────── 下一时刻状态 ←──────────┘

阶段 B0（真机链路先通：用 Crazyflie 固件自带 PID，不接 RL 策略，等硬件就位）
  Vicon pose --> vicon_bridge --/a03/state--> setpoint_bridge --> Crazyflie（原厂固件 PID，收姿态/推力 setpoint）--> 机体
  （目的：先把 Vicon → ROS 2 → 飞控 → 机体、遥测、急停、日志 全部跑通；这一步不需要训练/写 PID）

阶段 B1（RL 策略上真机）
  Vicon pose --> vicon_bridge --/a03/state--> policy_node --/a03/motor_cmd--> crazyflie_bridge --> Crazyflie（需固件旁路/替换板载 PID）
```

> 注意：阶段 A 用我们训练的 RL 策略验证 ROS 接口；阶段 B0 用固件 PID 验证**真机链路**；阶段 B1 再把 RL 策略接上（4 路 throttle 直接下发）。B0 → B1 分开做，避免第一次真机飞行就依赖未验证的模型。

**验收标准（阶段 A）**：用 checkpoint `checkpoints/g4_rotor1_cz020_2m`、seed 100000、配置 `checkpoints/g4_rotor1_cz020_2m/meta.json` 里的完整 config，经 ROS 2 链路跑一回合，结果与离线评估一致：

| 项目 | 离线参考值（必须复现） |
|---|---|
| 回合长度 / 终止原因 | 600 步 / `time_limit` |
| 末位置误差 | ≈ 0.079 m |
| 峰值位置误差 | ≈ 0.167 m |
| 名义策略 `g3_nominal_gpd_cz020_1m`，seed 100000 | 600 步，末误差 0.013 m，峰值 0.125 m |
| 动作一致性（M1） | ROS 节点输出的动作与离线 `model.predict(obs, deterministic=True)` 逐位一致（\|Δ\| < 1e-6） |

---

## 2. 必须遵守的接口约定（来自代码，不要重新发明）

相关文件：`envs/interface.py`、`envs/gpd_env.py`、`envs/config.py`。

### 2.1 观测（170 维 = 17 × 10）

- 每帧 17 个数，顺序固定（`envs/interface.py::OBS_FRAME_FIELDS`）：
  1. `position_error` 3：目标 (0,0,1) − 当前位置，世界系 ENU，米，尺度 1.0
  2. `linear_velocity` 3：世界系线速度 m/s，尺度 1.0
  3. `attitude_quaternion` 4：body→world 单位四元数，Hamilton，scalar-last `(x, y, z, w)`，`w ≥ 0`，尺度 1.0
  4. `angular_velocity` 3：机体系 FLU 角速度 rad/s，尺度 10.0
  5. `last_motor_command` 4：上一控制步的归一化电机指令 `u_{t-1}`，`[0,1]`，尺度 1.0
- 叠最近 `history_len=10` 帧，**最旧在前**；`reset` 时把初始帧重复 10 次（不是补零）。
- 归一化：先除以尺度（向量 `[1,1,1, 1,1,1, 1,1,1,1, 10,10,10, 1,1,1,1]`），再 `clip(±10)`，`float32`。
- **直接复用 `envs.interface.ObservationBuffer`**（`ObservationBuffer.from_config(config)`、`.reset(state, last_u)`、`.push(state, last_u)`、`observation_frame(state, target, last_u)`），不要自己重写归一化。
- **故障信息永远不进观测**（没有 rotor_id / failure_time / effectiveness）。

### 2.2 动作（4 维 throttle）

- 4 个归一化电机指令 `u ∈ [0,1]`，顺序固定 **R0 FR、R1 FL、R2 RL、R3 RR**（`ROTOR_LAYOUT`）；悬停指令 ≈ `2/3 = 0.6667`。
- 策略输出的是 **throttle（执行端指令）**，不是 thrust、不是姿态/角速度设定。仿真里"→ RPM = u·MAX_RPM → F = KF·RPM²、τz = KM·RPM²"是**被控对象模型**在算物理结果，不属于控制指令层（不要在 ROS 链里再加 PID/混控）。
- 环境中 `_preprocessAction` 会把故障旋翼指令乘 effectiveness（仿真由 env 做；真机需在飞控端/固件做）。

### 2.3 状态（`VehicleState`）

- `position`：世界 ENU，m（目标 `(0, 0, 1.0)`）
- `velocity`：世界系，m/s
- `quaternion`：body→world，`(x, y, z, w)`，`w ≥ 0`（`canonicalize_quaternion`）
- `angular_velocity`：机体系 FLU，rad/s

### 2.4 时序

- 控制 60 Hz（`control_dt = 1/60 s`）；仿真物理 240 Hz（每个控制步 4 个子步，由 env 内部处理）。一条动作保持 1 个控制步。
- 一局 10 s = 600 控制步；回合结束（600 步或 crash）后需要重置观测 buffer。

### 2.5 策略加载（与 `eval/evaluate.py` / `eval/replay.py` 相同）

```python
import json, copy, torch
from stable_baselines3 import PPO
from envs.config import apply_override
from envs.interface import ObservationBuffer, VehicleState

ckpt_dir = "checkpoints/g4_rotor1_cz020_2m"          # 任一 checkpoint 目录
meta = json.load(open(f"{ckpt_dir}/meta.json", encoding="utf-8"))
config = copy.deepcopy(meta["config"])                # 已解析的完整配置（含 observation 段）
buf = ObservationBuffer.from_config(config)           # 用配置里的 history_len / scales / clip
model = PPO.load(f"{ckpt_dir}/model.zip", device="cpu")
model.policy.set_training_mode(False)
action, _ = model.predict(obs, deterministic=True)    # obs: np.float32 (170,)
action = np.clip(np.asarray(action).reshape(-1), 0.0, 1.0)
```

如需覆盖参数：`apply_override(config, "faults.fixed.failure_time_s=4.0")`（仅仿真 bridge 用；策略节点不需要）。

### 2.6 模型文件与部署（训练产物是什么、怎么上线）

- **训练产物**（`checkpoints/<run>/`）：
  - `model.zip`：SB3 PPO 策略权重（MLP 170→64→64→4，约 1.5 万参数，fp32 ≈ 60 KB）；
  - `config.yaml` / `meta.json`：本次完整配置 + hash（**必须与 `model.zip` 一起部署**——观测的 `history_len` / `scales` / `clip` / 目标点 / `control_hz` 都在 `meta.json` 的 `config` 里；只拷 `model.zip` 不够）；
  - `logs/`、`results/<run>/learning_curve.png`：训练记录，不是部署文件。
- **PC 端部署（先做）**：`policy_node` 在 Ubuntu PC 上 `PPO.load(..., device="cpu")`，60 Hz 推理；模型很小，CPU 足够。部署时必须保证输入与训练一致：世界系 ENU、body→world 四元数 scalar-last `(x,y,z,w)`、`w ≥ 0`、目标 (0,0,1)、上一控制步指令、初始帧重复 10 次——用 `ObservationBuffer.from_config(meta["config"])` 即可。推理用 `deterministic=True`。
- **机载部署（以后可选）**：把 15k 参数导出为 C 数组放进 STM32F405 固件（≈ 60 KB）机上推理；仍要绕过固件默认 PID（见 §5）。不在本次范围内。
- 不要把故障编号/时刻/有效性喂给网络（训练时观测里就没有）。

---

## 3. Ubuntu 侧准备（先把环境跑通再写 ROS）

当前主力在 Windows；Ubuntu 上要做的事：

```bash
# 0) 系统与 ROS 检查
lsb_release -a            # 应为 Ubuntu 22.04
ls /opt/ros               # 应为 humble（Ubuntu 22.04 原生）；echo $ROS_DISTRO 也可查
cd ~/path/to/MECH4429_quadrotor_position_hold
git pull                  # 最新 main（含 docs/、run_demo.py、train_quadrotor.py、eval_quadrotor.py）

# 1) 项目 Python 环境（conda）
conda activate uav-g3     # 或按 environment.yml 新建：conda env create -f environment.yml
python -m pytest tests -q          # 期望 89 项全绿
python tools/platform_check.py     # 核对跨机器一致性指纹（与 Windows 对比）
python run_demo.py --demo nominal --record /tmp/test.gif   # 冒烟（不需要窗口）
```

**Python 版本坑（必须处理）**：ROS 2 Humble 的 `rclpy` 是给系统 **Python 3.10** 的；我们的 `uav-g3` 是 Python 3.12。二选一：

- **方案 A（推荐先试）**：新建一个 Python 3.10 的 venv，继承系统包（才有 `rclpy`），装推理依赖：
  ```bash
  source /opt/ros/humble/setup.bash
  python3.10 -m venv --system-site-packages ~/venvs/a03ros
  source ~/venvs/a03ros/bin/activate
  pip install numpy torch --index-url https://download.pytorch.org/whl/cpu
  pip install stable-baselines3 gymnasium pyyaml
  python -c "import rclpy, torch, stable_baselines3; print('ok')"
  ```
- **方案 B（解耦）**：ROS 节点只用系统 Python 3.10（`rclpy` + numpy），把状态经 ZeroMQ/TCP 发给跑在 `uav-g3` 的推理进程，再收回动作。多一个进程，但不动两个环境。
- 另外：`source /opt/ros/humble/setup.bash` 会设置 `PYTHONPATH`，和 conda 混用时可能覆盖包；我们的 `run.py` 等脚本会主动 pop `PYTHONPATH`，ROS 节点则必须在 source 过 ROS 的环境里运行。写一个 `run_ros.sh` 固定两个环境。

---

## 4. ROS 2 包设计（建议放在仓库内 `ros2_ws/`）

```text
MECH4429_quadrotor_position_hold/ros2_ws/
└── src/a03_policy/
    ├── package.xml              # ament_python；deps: rclpy, std_msgs, geometry_msgs, nav_msgs, std_srvs
    ├── setup.py                 # entry_points: policy_node, sim_bridge, (以后) vicon_bridge, crazyflie_bridge
    ├── a03_policy/
    │   ├── __init__.py
    │   ├── policy_node.py       # 核心：/a03/state -> /a03/motor_cmd
    │   ├── sim_bridge.py        # 仿真：GPDQuadrotorEnv <-> ROS 话题
    │   ├── parity_check.py      # M1：离线轨迹回放，验证观测/动作与离线完全一致
    │   ├── vicon_bridge.py      # 阶段 B
    │   └── crazyflie_bridge.py  # 阶段 B
    └── launch/sim_demo.launch.py
```

（`ros2_ws/build/ install/ log/` 加入 `.gitignore`，源码入 git。）

### 4.1 话题（初始用标准消息，减少编译依赖）

| 话题 | 类型 | 说明 |
|---|---|---|
| `/a03/state` | `nav_msgs/msg/Odometry` | `header.frame_id = "world"`，`child_frame_id = "body"`；`pose.pose`：position（世界 ENU）+ orientation（body→world，x,y,z,w）；`twist.twist.linear` = 世界系线速度；`twist.twist.angular` = 机体系角速度；`header.stamp` 用当前时间 |
| `/a03/motor_cmd` | `std_msgs/msg/Float32MultiArray` | `data` 长度 4，范围 [0,1]，顺序 R0 FR, R1 FL, R2 RL, R3 RR |
| `/a03/episode_reset` | `std_msgs/msg/Empty` | 新一局开始时发一次（用于清空观测 buffer；sim_bridge 重置 env 时发布，policy_node 收到后清除 buffer 状态） |
| `/a03/sim_status` | `std_msgs/msg/String`（JSON 文本） | sim_bridge 发布：`step, done, done_reason, position_error_m, scenario(仅日志)` |

QoS：全部用默认 reliable、volatile、深度 10 即可；频率：state/motor_cmd 60 Hz。

### 4.2 `policy_node.py`（核心，必须严格复刻 env 的观测顺序）

参数（ROS 参数或 yaml）：`checkpoint_dir`（默认 `checkpoints/g4_rotor1_cz020_2m`，相对仓库根目录）、`hover_command`（默认 `0.6666666666666666`，即 `HOVER_ACTION`；从 `meta.json` 里 `env` 相关或直接 2/3 —— 训练时 `reset` 初始帧的 `last_motor_command` 就是它）。

流程（与 `gpd_env.py` 的 `_computeObs` / `reset` 一一对应）：

1. 启动：读 `meta.json` → `ObservationBuffer.from_config(config)` → 加载 `model.zip`（CPU，deterministic，`set_training_mode(False)`）；`last_u = np.full(4, hover_command)`；`first = True`。
2. 收到 `/a03/episode_reset` → `first = True; last_u = hover_command`。
3. 收到 `/a03/state`（转换为 `VehicleState`，注意 `canonicalize_quaternion`、`w≥0`、float64）：
   - 若 `first`：`obs = buf.reset(state, last_u)`；`first = False`
   - 否则：`obs = buf.push(state, last_u)`（`last_u` 是上次发的动作）
   - `a, _ = model.predict(obs, deterministic=True)`；`a = clip(a, 0, 1).astype(float32)`
   - 发布 `/a03/motor_cmd`（`data = a.tolist()`）；`last_u = a`
4. 记录日志：每步 `a`、收到的 state（可存 CSV）；可选：统计接收→发布延迟。

**注意**：`last_motor_command` 是"上一控制步的动作"，不是当前要算的动作；顺序错了动作会全错。用 `parity_check.py` 验证。

### 4.3 `sim_bridge.py`（仿真桥）

- 启动：`config = meta["config"]`（同 checkpoint；可接受 `--set` 覆盖，如 `faults.fixed.failure_time_s=4.0`）；`env = make_env(config)`；`env.reset(seed=100000)`（seed 可参数化）。
- 循环（`rclpy` 60 Hz wall timer，或 `--fast` 不等时钟）：
  1. 从 `env.state` 组 `Odometry` 发布 `/a03/state`（`header.stamp = node.get_clock().now()`），或者每发一次状态等一次 `/a03/motor_cmd`（推荐：发状态后等待动作回调，超时 0.5 s 保护）。
  2. 收到 `/a03/motor_cmd` → `env.step(a)` → 记录 `info["position_error_m"]`、`done_reason`。
  3. 若 `terminated or truncated`：发布 `/a03/sim_status`（JSON：`steps, done_reason, final_error, peak_error`）；按需自动 `env.reset(seed=...)` 并发布 `/a03/episode_reset`。
- 回合结束打印与离线一致的对照（见 §1 表）。`env.step` 内部已经包含故障注入（`_preprocessAction`）与 240 Hz 物理，不需要在 ROS 层重复。
- 如果只做速度优先，可以先不用 60 Hz 实时：`--fast` 直接把 600 步跑完（几秒），再逐步改回实时验证 60 Hz 时序。

### 4.4 `parity_check.py`（M1 验收，先把这一步做出来）

不用 ROS，直接验证 `policy_node` 的观测/动作逻辑与离线一致：

1. 离线用 `eval/replay.py::record_episode` 或自己循环跑一回合（`g4_rotor1_cz020_2m`, seed 100000），保存每步的 `VehicleState` 与动作序列 `a_ref[k]`。
2. 用与 `policy_node` 相同的代码路径（`ObservationBuffer` + `predict`），把保存的 state 序列喂进去，得到 `a_ros[k]`。
3. 断言 `max|a_ros − a_ref| < 1e-6`；再检查 `k=0..599` 全对、末误差 0.079 m。通过后再写 ROS 节点。

### 4.5 Launch

`launch/sim_demo.launch.py`：参数 `checkpoint_dir`、`seed`（默认 100000）、`episode`、`fast`（bool）；启动 `sim_bridge` 与 `policy_node` 两个节点。运行示例：

```bash
source /opt/ros/humble/setup.bash
source ~/venvs/a03ros/bin/activate
cd MECH4429_quadrotor_position_hold/ros2_ws
colcon build --symlink-install
source install/setup.bash
ros2 launch a03_policy sim_demo.launch.py checkpoint_dir:=checkpoints/g4_rotor1_cz020_2m seed:=100000
```

（`a03_policy` 需要能 import 仓库的 `envs` 包：在节点里把仓库根目录加进 `sys.path`，或用参数 `repo_root` 指定。）

---

## 5. 阶段 B：真机侧要接的东西（先不用做，但要知道）

**先后顺序**：先 **B0**（固件自带 PID 把 Vicon→ROS 2→飞控→机体的链路、悬停、急停、日志跑通）→ 再 **B1**（换我们的 RL 策略：4 路 throttle 下发）。B0 不需要写 PID、不需要训练，直接用 Crazyflie 原厂固件的姿态/位置 PID。

**PID 基线与本链路的关系（避免混淆）**：仿真里的对比基线 PID（上游 `third_party/gym_pybullet_drones/control/DSLPIDControl.py`，串级 PID + 固定 mixer；需要时在 gpd 环境里正常名义悬停、断桨后失效，作为 RL 对照）是**另一项独立任务**，不属于本 ROS 链路的验收；PID 不需要训练，只是调好的增益。

1. **Vicon → `/a03/state`**：Vicon 系统需提供 ROS 2 pose 话题（问清实验室 Vicon 的接口：Datastream SDK / VRPN / 现有 bridge）。写 `vicon_bridge` 订阅 pose → 转为 `nav_msgs/Odometry`（注意坐标轴是否 ENU、四元数顺序、时间戳；需要标定/坐标变换一次）。拿到的是位置/姿态，速度可由差分/估计算。
2. **Crazyflie 通信**：`crazyflie-lib-python (cflib)` + Crazyradio 2.0/PA；Linux 需装 udev rules（`crazyflie-lib-python` 自带脚本）；参考 `MECH4429/Reference/rl_guidance_node`（`policy_node.py`、`hardware_experiments/`、`README`）看它如何与 Crazyflie + Lighthouse/Vicon 交互（它是 ROS 2 节点）。
3. **最关键的未决点：电机指令怎么下发给 Crazyflie**。Crazyflie 固件默认跑板载 PID，收的是姿态/推力设定（roll/pitch/yaw/thrust）；我们的策略输出的是 4 路 throttle。要直接施加 throttle，需要：
   - 固件层旁路/替换控制器（在 crazyflie-firmware 里接收 4 路 motor power 并直接设置电机），或通过 `motorPowerSet` 调试参数（不安全，仅台架），或
   - 在 `crazyflie_bridge` 里把 throttle 映射成固件可接受的形式（这等于加回了混控/内环，要讨论是否可接受）。
   先读 `rl_guidance_node` 的做法再决定。**在真机之前，阶段 A 的仿真链路与 bench 测试（拆桨）必须通过。**
4. **throttle → 推力映射**：仿真用 cf2x URDF 的 `KF·RPM²`、`T/W=2.25`；导师指出真实 Crazyflie 的推重比达不到 2.25，需要实测/查数据后更新（另列任务，不在本 ROS 方案内）。真机 bridge 里 PWM→rpm→推力也要对应修正。
5. **安全**：螺旋桨保护/安全网；先拆桨 bench 测试（电机动、油门阶梯、急停）；再系留/网内悬停；故障注入（固件把某个电机输出强制 0）单独测试。急停：Crazyradio 断开或固件 kill switch。

---

## 6. 里程碑 / 验收清单（做完一项勾一项）

- [ ] **M0 Ubuntu 基线**：`pytest tests -q` 89 项通过；`tools/platform_check.py` 指纹与 Windows 一致；`run_demo.py --demo nominal --record` 能出 GIF。
- [ ] **M1 观测/动作一致性**（`parity_check.py`）：与离线 `predict` 逐位一致（< 1e-6）。
- [ ] **M2 ROS 仿真闭环**：`sim_demo.launch.py` 跑 `g4_rotor1_cz020_2m` seed 100000 → 600 步、`time_limit`、末误差 ≈ 0.079 m、峰值 ≈ 0.167 m（与 `eval` 离线一致）；`g3_nominal_gpd_cz020_1m` → 600 步、末误差 ≈ 0.013 m。
- [ ] **M3 时序**：实测 60 Hz 周期、状态→动作→step 的延迟（记均值/最大）。
- [ ] **M4 Vicon bridge**：Vicon pose 话题 → `/a03/state`（标定后）。
- [ ] **M5 台架**：Crazyradio 连上，拆桨，固件 PID 链路 + 急停测试（B0 准备）。
- [ ] **M6 真机链路（B0，固件 PID）**：Vicon → ROS 2 → 飞控 setpoint → Crazyflie 原厂 PID，网内/系留稳定悬停；遥测、急停、日志可用。**不需要 RL 模型。**
- [ ] **M7 电机接口（B1 前提）**：确认并实现 4 路 throttle 如何下发到 Crazyflie（固件旁路/替换板载 PID；throttle→PWM/推力映射），拆桨台架验证。
- [ ] **M8 RL 策略真机悬停（B1）**：网内/系留，加载 `model.zip` + `meta.json`，名义策略先飞稳（先不用故障）。
- [ ] **M9 真机故障**：固件注入单桨失效，逐步复现仿真结论（注意安全）。

---

## 7. 参考资料（仓库内）

- 接口与观测：`envs/interface.py`（`OBS_FRAME_FIELDS`、`ObservationBuffer`、`ObservationBuffer.from_config`、`observation_frame`、`VehicleState`、`ROTOR_LAYOUT`）
- 主环境：`envs/gpd_env.py`（`GPDQuadrotorEnv`、`reset`、`step`、`_preprocessAction`、`HOVER_ACTION`）
- 评估与回放：`eval/evaluate.py`、`eval/replay.py`（`record_episode` 的加载与回放模式）
- 配置：`envs/config.py`、`checkpoints/<run>/meta.json`、`configs/*.yaml`
- 参考实现：`MECH4429/Reference/rl_guidance_node`（ROS 2 nodes：`policy_node.py`、`pid_node.py`、`launch_policy.py`、`hardware_experiments/`）
- 演示工具：`run_demo.py`（`--lang zh/en`）、`eval_quadrotor.py`、`train_quadrotor.py`
- 本仓库 git：`https://github.com/albertpang123/MECH4429_A03`（`main`）

## 8. 向 Albert 汇报时要带的东西

1. 改动文件列表 + 新增 ROS 包路径；
2. M0–M3 的运行命令与输出（特别是指纹、pytest 数量、M2 的步数/末误差/峰值误差、延迟统计）；
3. 遇到的问题（Python 3.10/3.12、rclpy/torch 安装、Vicon 接口未知点）；
4. 部署确认：`model.zip` + `meta.json` 一起用、`ObservationBuffer.from_config(meta["config"])`、deterministic；不要只拷 `model.zip`。
