#!/usr/bin/env python3
"""MECH4429 A03 — live simulation demo launcher.

Open one terminal / press Run in the editor. No arguments needed:

    python run_demo.py

What this is (and is not)
--------------------------
* NOT a video: every run loads the checkpoint, rolls the saved policy out for
  one deterministic evaluation episode (seed 100000 = evaluation episode 0,
  the same seed eval/evaluate.py uses), and only then opens a PyBullet window
  to draw that episode at 1x speed.
* NOT interactive physics: the trajectory is computed headless first (the
  environment's own dynamics) and PyBullet then animates the model along it
  (see eval/replay.py). Dragging the mouse orbits the camera; it does not
  push the vehicle.
* A parameter changed with --set is applied to the checkpoint's recorded
  config BEFORE the rollout, so the flight you see really is the result of
  the changed parameter. Unknown keys are rejected (envs.config.apply_override).

Window controls: Ctrl + left-drag to orbit, scroll to zoom, space pauses, q quits.
After the episode ends the window stays on the last frame until you close it or press q.

Menu usage
----------
    python run_demo.py                       # interactive menu, loops until q
    python run_demo.py --list                # print the presets and exit
    python run_demo.py --demo fault-realloc  # run one preset and exit
    python run_demo.py --demo fault-realloc --set faults.fixed.failure_time_s=4.0
    python run_demo.py --checkpoint checkpoints/g4_rotor1_cz020_2m \\
        --set faults.fixed.rotor_id=2 --episode 0
    python run_demo.py --demo nominal --record demo.gif    # GIF instead of a window
    python run_demo.py --lang zh             # menu and output in Chinese （中文菜单/中文输出）

Inside the menu type `zh` / `en` (or `lang zh` / `lang en`) to switch the menu language;
`--lang zh` starts in Chinese. The default is English.

Inside the menu you can also append overrides after the number:
    2 faults.fixed.failure_time_s=4.0
    14 env.target_position=[0.5,0.0,1.0]
    1 env.gpd_physics=pyb_drag        (no spaces inside a list value)

Demo-time parameters (the knobs that change the flight)
-------------------------------------------------------
Key names are the ones in configs/base.yaml (--set PATH=VALUE, same syntax as
train/train_ppo.py). Overrides edit a copy of the checkpoint's config; the
files on disk are not touched.

  faults.fixed.rotor_id             0-3   which rotor fails (R0 FR, R1 FL, R2 RL, R3 RR)
  faults.fixed.failure_time_s       s     when it fails (quantised to the control grid)
  faults.fixed.effectiveness        0-1   residual thrust after failure (0 = dead)
  faults.mode                       nominal | fixed | random
  env.target_position               [x, y, z] m, world ENU
  env.gpd_physics                   pyb | pyb_gnd | pyb_drag | pyb_dw | pyb_gnd_drag_dw
  reset.position_jitter_m           m     (also velocity_jitter_mps, tilt_jitter_deg, yaw_jitter_deg)
  termination.crash_z               m
  reward.*, observation.*           these shape TRAINING only; on a fixed policy
                                    a reward change alters only the printed return,
                                    and an observation change feeds the network
                                    inputs it was not trained on (usually breaks
                                    it). To see their effect use the trained
                                    ablation checkpoints in the presets.

Verified on 2026-12-16 (one deterministic episode, seed 100000, gpd/CPU):

  checkpoint g4_rotor1_cz020_2m (trained: rotor 1 @ 2.0 s, eff 0.0)
    (no override)                        600 steps, final error 0.079 m   holds
    faults.fixed.failure_time_s=4.0      600 steps, final error 0.081 m   holds
    faults.fixed.failure_time_s=6.0      600 steps, final error 0.059 m   holds
    faults.fixed.effectiveness=0.5       159 steps, crash                 fails
    faults.fixed.rotor_id=0 / 2 / 3      151 / 149 / 151 steps, crash      fails
    env.target_position=[0.5,0.0,1.0]    600 steps, final error 0.07 m    holds
    env.target_position=[0.3,0.0,1.0] + failure_time_s=4.0
                                         600 steps, final error 0.08 m    holds
    reset.position_jitter_m=0.25         600 steps, final error 0.07 m    holds
    env.gpd_physics=pyb_drag             600 steps, final error 0.075 m   holds
  checkpoint g3_nominal_gpd_cz020_1m (nominal hover, 1M, seed 0)
    env.target_position=[0.5,0.0,1.0]    600 steps, final error 0.010 m   holds
    env.target_position=[0.0,0.0,0.8]    600 steps, final error 0.010 m   holds
    env.target_position=[0.0,0.0,1.3]    600 steps, final error 0.010 m   holds
    env.gpd_physics=pyb_drag             600 steps, final error 0.018 m   holds
    faults.mode=fixed faults.fixed.rotor_id=1 faults.fixed.failure_time_s=2.0
    faults.fixed.effectiveness=0.0       150 steps, crash                 fails

Reading of the three failures: the 2M policy was trained for ONE fault
(rotor 1, complete loss); a different rotor, or half thrust, is a different
fault and needs its own training (see preset "half-thrust" for eff 0.5).
That is exactly the argument for the random-fault curriculum.

中文说明
--------
* 每次运行都会加载 checkpoint，用它的配置（可被 --set 覆盖）现场跑一回合
  确定性评估（seed 100000 = 评估第 0 局，和 eval/evaluate.py 一致），然后在 PyBullet 窗口里
  按 1× 速度把这一集画出来。
* 也不是交互式物理仿真：轨迹先 headless 算好，PyBullet 只是沿轨迹播放模型；鼠标只能转镜头。
* --set 改的参数在 rollout 之前就生效，所以看到的飞行就是改参数后的真实结果；
  写错的键名会被拒绝（envs.config.apply_override），不会悄悄用旧值。
* 窗口操作：Ctrl+左键拖动旋转视角，滚轮缩放，空格暂停，q 退出；播完停在最后一帧，
  关窗口或按 q 回到菜单。
* 菜单：`python run_demo.py` 进入交互菜单（15 个预设：1–10 核心展示，11–15 现场改参数演示），
  可输入 “编号 路径=值” 临时加覆盖参数，例如 `2 faults.fixed.failure_time_s=4.0`。
  菜单里输入 zh / en（或 lang zh / lang en）切换中英文；命令行加 --lang zh 直接以中文启动（默认英文）。
* 常用命令行：
    python run_demo.py --list
    python run_demo.py --demo fault-realloc
    python run_demo.py --demo late-fault
    python run_demo.py --demo fault-realloc --set faults.fixed.failure_time_s=6.0
    python run_demo.py --checkpoint checkpoints/g4_rotor1_cz020_2m --set faults.fixed.rotor_id=2
    python run_demo.py --demo nominal --record demo.gif
* 可调参数（键名同 configs/base.yaml，现场用 --set 路径=值 覆盖）：
    faults.fixed.rotor_id / faults.fixed.failure_time_s / faults.fixed.effectiveness、faults.mode、
    env.target_position、env.gpd_physics、reset.*、termination.crash_z
  改了不会改变动作的：reward.*（只影响打印的回报）与 observation.*（喂给网络未见过的输入，
  通常会崩）——要看效果请用已经训好的消融 checkpoint（预设 7–10）。
* 实测（单集 seed 100000，gpd/CPU）：
    2M 故障策略 g4_rotor1_cz020_2m（训练设定：1 号桨 2.0 s 完全失效）
      不改                             600 步，末误差 0.079 m   保持
      failure_time_s=4.0 / 6.0         600 步，末误差 0.081 / 0.059 m   保持
      effectiveness=0.5                159 步坠毁                失败（半推力要用 half-thrust 预设）
      rotor_id=0 / 2 / 3               151 / 149 / 151 步坠毁     失败（只训练过 1 号桨）
      target_position=[0.5,0.0,1.0]    600 步，末误差 0.07 m    保持
      reset.position_jitter_m=0.25     600 步，末误差 0.07 m    保持
      gpd_physics=pyb_drag             600 步，末误差 0.075 m   保持
    名义策略 g3_nominal_gpd_cz020_1m
      target_position=[0.5,0.0,1.0]    600 步，末误差 0.010 m   保持
      gpd_physics=pyb_drag             600 步，末误差 0.018 m   保持
      外加减 1 号桨 2.0 s 完全失效      150 步坠毁               失败
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REEXEC_MARKER = "RUN_DEMO_REEXECUTED"
_WINDOWS = os.name == "nt"
NEEDED = ("numpy", "gymnasium", "stable_baselines3", "torch", "pybullet")


# ------------------------------------------------------------------ interpreter
# 解释器：当前 Python 缺少依赖时，自动切换到项目环境
# 顺序：UAV_PYTHON → conda uav-g3 → /home/albertpang/... → Windows 便携环境 .scratch/gpd_win（经 micromamba run 激活）
def _candidates() -> list[list[str]]:
    # 候选解释器命令前缀（按顺序尝试；micromamba 一项用于激活 Windows 便携环境）
    out: list[list[str]] = []
    if os.environ.get("UAV_PYTHON"):
        out.append([os.environ["UAV_PYTHON"]])
    out.append([str(Path.home() / "miniconda3" / "envs" / "uav-g3"
                    / ("python.exe" if _WINDOWS else "bin/python"))])
    out.append(["/home/albertpang/miniconda3/envs/uav-g3/bin/python"])
    portable = ROOT.parents[1] / ".scratch" / "gpd_win"
    out.append([str(portable / "Library" / "bin" / "micromamba.exe"),
                "run", "-p", str(portable / "env"), "python"])
    return out


def _clean_env() -> dict:
    # 清掉 PYTHONPATH（防 ROS 污染）；固定用 CPU；避免 torch 与 numpy 两套 OpenMP 冲突
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _missing_packages() -> list[str]:
    import importlib.util

    return [name for name in NEEDED if importlib.util.find_spec(name) is None]


def _ensure_project_env() -> None:
    """Re-exec under the project interpreter when the current one lacks the packages.

    当前解释器缺包时，用项目环境重新执行本脚本（子进程方式，保留退出码；REEXEC_MARKER 防死循环）。
    """
    missing = _missing_packages()
    if not missing:
        return
    if os.environ.get(REEXEC_MARKER):
        raise SystemExit(
            "run_demo.py: still missing packages after re-exec: " + ", ".join(missing)
        )
    probe = "import " + ", ".join(NEEDED)
    for prefix in _candidates():
        if not Path(prefix[0]).exists():
            continue
        ok = subprocess.run(prefix + ["-c", probe], env=_clean_env(),
                            capture_output=True).returncode == 0
        if not ok:
            continue
        env = _clean_env()
        env[REEXEC_MARKER] = "1"
        print(f"[run_demo] switching to {Path(prefix[0]).name}", flush=True)
        raise SystemExit(subprocess.run(
            prefix + [str(Path(__file__).resolve()), *sys.argv[1:]], env=env
        ).returncode)
    raise SystemExit(
        "run_demo.py: no project environment found (tried UAV_PYTHON, the conda env "
        "uav-g3, and .scratch/gpd_win)."
    )


# ------------------------------------------------------------------ presets
# checkpoint paths are relative to the repository root.
# zoom = fixed camera distance (m). 0.5 is the close view used for the GIFs;
# None lets the camera frame the whole trajectory (use for falls / drift).
#
# 预设字段说明（菜单按顺序编号 1–15）：
#   key         命令行 --demo 用的短名
#   checkpoint  相对仓库根目录的 checkpoint（checkpoints/<name>）
#   zoom        固定相机距离（米）：0.5 = 录 GIF 用的近景；None = 自动框住整条轨迹（坠落/漂移用）
#   overrides   现场改参数的 --set，作用在 checkpoint 记录的配置上（不改磁盘文件）
#   note        菜单里显示的一句话看点
PRESETS: list[dict] = [
    # --- core story ----------------------------------------------------------
    # —— 核心展示：名义悬停 / 断桨恢复 / 退化解 / 1M 失败解 / 半推力 / 趴地
    dict(key="nominal", title="Nominal hover (1M, seed 0)",
         title_zh="名义悬停（1M，种子 0）",
         checkpoint="checkpoints/g3_nominal_gpd_cz020_1m", zoom=0.5,
         note="Policy holds (0, 0, 1) m from a +-10 cm start; error settles to ~1-3 cm.",
         note_zh="策略从 ±10 cm 扰动起点回到并保持 (0, 0, 1) m，误差收敛到约 1–3 cm。"),
    dict(key="fault-realloc", title="Rotor 1 fails at 2.0 s — re-allocation (2M, seed 0)",
         title_zh="1 号桨 2.0 s 断桨 — 重新分配（2M，种子 0）",
         checkpoint="checkpoints/g4_rotor1_cz020_2m", zoom=0.5,
         note="Rotor 1 (front-left) turns red at 2.0 s; vehicle dips, re-allocates, holds to ~7 cm while spinning.",
         note_zh="1 号桨（左前）2.0 s 变红；机身下沉后三桨重新分配，约 2 s 稳住，误差 ≈7 cm，同时绕 yaw 自旋。"),
    dict(key="fault-degenerate", title="Rotor 1 fails at 2.0 s — degenerate / pre-crippled (2M, seed 2)",
         title_zh="1 号桨 2.0 s 断桨 — 退化解 / 预先关桨（2M，种子 2）",
         checkpoint="checkpoints/g4_rotor1_cz020_2m_s2", zoom=0.5,
         note="Rotor 1 is commanded 0 from t = 0; the 2.0 s fault is a non-event. Why random-fault training is next.",
         note_zh="从 t = 0 起就把 1 号桨指令给 0；2.0 s 的故障对它无影响。这正是下一步要做随机故障训练的原因。"),
    dict(key="fault-fail-1m", title="Rotor 1 fails at 2.0 s — 1M policy crashes (seed 0)",
         title_zh="1 号桨 2.0 s 断桨 — 1M 策略坠毁（种子 0）",
         checkpoint="checkpoints/g4_rotor1_fixed_cz020_1m", zoom=None,
         note="Same fault, 1M steps of training: tumbles and hits the floor (0/20 episodes).",
         note_zh="同样故障、只训练 1M 步：翻倒落地（0/20 局存活）。"),
    dict(key="half-thrust", title="Half thrust (eff 0.5) at 2.0 s — recovered (1M, seed 1)",
         title_zh="半推力（eff 0.5）2.0 s — 恢复（1M，种子 1）",
         checkpoint="checkpoints/g4_eff-001", zoom=0.5,
         note="Partial loss is absorbed without losing position (20/20).",
         note_zh="部分失效被吸收，位置不掉（20/20）。"),
    dict(key="lying-crashz005", title="crash_z = 0.05 — the policy lies on the floor (1M, seed 0)",
         title_zh="crash_z = 0.05 — 策略学会趴在地上（1M，种子 0）",
         checkpoint="checkpoints/g3_nominal_gpd_1m", zoom=None,
         note="Reward-hacking artefact: falls to the floor and stays (z = 0.061 m, error 0.94 m).",
         note_zh="奖励 hack 的实例：掉到地上不动（z = 0.061 m，位置误差 0.94 m）。"),
    # --- studies of 12-15 ---------------------------------------------------
    # —— 12-15 的两组研究：奖励权重（w_p）与观测输入消融
    dict(key="reward-wp5", title="Reward tuning w_p = 5.0 — nominal hover (1M, seed 0)",
         title_zh="奖励调参 w_p = 5.0 — 名义悬停（1M，种子 0）",
         checkpoint="checkpoints/wp-001", zoom=0.5,
         note="Tighter hover than preset 1 (RMSE 0.018 vs 0.037 m): raising the position weight works.",
         note_zh="比预设 1 更稳（RMSE 0.018 vs 0.037 m）：提高位置权重有效。"),
    dict(key="input-clip1", title="Input ablation: clip = 1 — nominal hover (1M, seed 0)",
         title_zh="输入消融：clip = 1 — 名义悬停（1M，种子 0）",
         checkpoint="checkpoints/in_clip1-000", zoom=0.5,
         note="Tighter observation clipping; still hovers (RMSE 0.027 m).",
         note_zh="收紧观测裁剪；仍能悬停（RMSE 0.027 m）。"),
    dict(key="input-av1", title="Input ablation: angular-velocity scale x10 — partial failure (1M, seed 0)",
         title_zh="输入消融：角速度尺度 ×10 — 部分失败（1M，种子 0）",
         checkpoint="checkpoints/in_av1-000", zoom=None,
         note="Oversized angular-rate input; 17/20 episodes survive, RMSE 0.53 m.",
         note_zh="角速度输入被放大 10 倍；17/20 局存活，RMSE 0.53 m。"),
    dict(key="input-nonorm", title="Input ablation: normalise off — fails (1M, seed 0)",
         title_zh="输入消融：关归一化 — 失败（1M，种子 0）",
         checkpoint="checkpoints/in_nonorm-000", zoom=None,
         note="Without normalisation the angular-rate values dominate; 0/20 episodes.",
         note_zh="不归一化时角速度量级压过位置误差；0/20 局存活。"),
    # --- parameter changes you can show live (override the checkpoint config) -
    # —— 现场改参数演示：失效时刻 / 失效旋翼 / 失效程度 / 目标点 / 物理模型（已实测，见文件顶部）
    dict(key="late-fault", title="Change: failure time 2.0 s -> 4.0 s (2M, seed 0)",
         title_zh="改参数：失效时刻 2.0 s → 4.0 s（2M，种子 0）",
         checkpoint="checkpoints/g4_rotor1_cz020_2m", zoom=0.5,
         overrides=["faults.fixed.failure_time_s=4.0"],
         note="The policy reacts whenever the fault arrives: still holds (final error 0.081 m).",
         note_zh="策略在故障到来时才反应：仍能保持（末误差 0.081 m）。"),
    dict(key="wrong-rotor", title="Change: failed rotor 1 -> 2 (2M, seed 0)",
         title_zh="改参数：失效旋翼 1 → 2（2M，种子 0）",
         checkpoint="checkpoints/g4_rotor1_cz020_2m", zoom=None,
         overrides=["faults.fixed.rotor_id=2"],
         note="Trained only for rotor 1: crashes at ~149 steps. Argument for random-rotor training.",
         note_zh="只训练过 1 号桨：约 149 步坠毁。说明为什么下一步要随机旋翼训练。"),
    dict(key="partial-on-complete", title="Change: effectiveness 0.0 -> 0.5 on the complete-loss policy",
         title_zh="改参数：完全失效策略上 effectiveness 0.0 → 0.5",
         checkpoint="checkpoints/g4_rotor1_cz020_2m", zoom=None,
         overrides=["faults.fixed.effectiveness=0.5"],
         note="Half thrust is a different fault: this policy crashes at ~159 steps (use 'half-thrust' preset instead).",
         note_zh="半推力是另一种故障：这个策略约 159 步坠毁（半推力请用 half-thrust 预设）。"),
    dict(key="moved-target", title="Change: target (0,0,1) -> (0.5,0,1) m (nominal, 1M)",
         title_zh="改参数：目标点 (0,0,1) → (0.5,0,1) m（名义，1M）",
         checkpoint="checkpoints/g3_nominal_gpd_cz020_1m", zoom=None,
         overrides=["env.target_position=[0.5,0.0,1.0]"],
         note="Target shifted 0.5 m east; the policy still holds it (final error 0.010 m).",
         note_zh="目标点向东移 0.5 m；策略仍保持（末误差 0.010 m）。"),
    dict(key="with-drag", title="Change: physics pyb -> pyb_drag (nominal, 1M)",
         title_zh="改参数：物理模型 pyb → pyb_drag（名义，1M）",
         checkpoint="checkpoints/g3_nominal_gpd_cz020_1m", zoom=0.5,
         overrides=["env.gpd_physics=pyb_drag"],
         note="Linear drag switched on; still holds (final error 0.018 m).",
         note_zh="打开线性阻力；仍能保持（末误差 0.018 m）。"),
]

BY_KEY = {p["key"]: p for p in PRESETS}


# ------------------------------------------------------------------ one run
def _resolve(path_like: str) -> Path:
    # 把命令行/菜单给的 checkpoint 路径解析为 model.zip 的绝对路径（目录 → 目录/model.zip）
    p = Path(path_like)
    if not p.is_absolute() and not p.exists():
        p = ROOT / p
    if p.is_dir():
        p = p / "model.zip"
    if not p.exists():
        raise FileNotFoundError(f"checkpoint not found: {path_like}")
    return p


def run_one(checkpoint_path: str, overrides: list[str], *, episode: int = 0,
            seed: int | None = None, speed: float = 1.0, loop: bool = False,
            camera_distance: float | None = None, camera_yaw: float = 50.0,
            camera_pitch: float = -22.0, rotor_rps: float = 3.0,
            record: str | None = None, lang: str = "en") -> None:
    # 重依赖放在检查完解释器之后再导入
    import torch
    from stable_baselines3 import PPO

    from envs.config import apply_override
    from envs.env_factory import make_env
    from eval.replay import drawing_config, record_episode, run_replay

    zh = lang == "zh"
    # 读取 checkpoint 训练时记录的完整配置（meta.json），深拷贝后应用 --set 覆盖（不改磁盘文件）
    checkpoint = _resolve(checkpoint_path)
    meta = json.loads((checkpoint.parent / "meta.json").read_text(encoding="utf-8"))
    config = copy.deepcopy(meta["config"])
    for assignment in overrides:
        apply_override(config, assignment)

    none_txt = "(无 — 按 checkpoint 训练时的配置)" if zh else "(none — checkpoint config as trained)"
    print(f"\n{_pad('检查点' if zh else 'checkpoint', 10)}: {checkpoint.parent.name}", flush=True)
    print(f"{_pad('覆盖参数' if zh else 'overrides', 10)}: {', '.join(overrides) if overrides else none_txt}", flush=True)

    env = make_env(config)
    try:
        model = PPO.load(checkpoint, env=env, device="cpu")
        model.policy.set_training_mode(False)
        torch.set_num_threads(1)

        # 评估种子：默认 seed_start + episode（与 eval/evaluate.py 一致，episode 0 = 100000）
        seed_start = int(config.get("evaluation", {}).get("seed_start", 100000))
        ep_seed = int(seed) if seed is not None else seed_start + int(episode)
        # 先在环境里跑完一回合确定性评估（headless），得到轨迹后再交给 PyBullet 画
        ep = record_episode(model, env, ep_seed)

        steps = len(ep["action"])
        err = ep["error_m"]
        sc = ep["scenario"]
        reason = ep["done_reason"]
        if sc.get("rotor_id") is None:
            fault_txt = "无故障" if zh else "no fault"
        elif zh:
            fault_txt = f"旋翼 {sc['rotor_id']} 在 {sc['failure_time_s']} s 失效，eff {sc['effectiveness']}"
        else:
            fault_txt = f"rotor {sc['rotor_id']} at {sc['failure_time_s']} s, eff {sc['effectiveness']}"
        reason_map = {"crash": "坠毁", "time_limit": "到时限（截断）", "out_of_bounds": "出界"}
        reason_txt = f"{reason_map.get(reason, reason)} / {reason}" if zh and reason in reason_map else reason
        if zh:
            print(f"{_pad('回合', 10)}: seed {ep_seed} | {fault_txt} | 目标 {ep['target'].tolist()}", flush=True)
            print(f"{_pad('结果', 10)}: {steps} 步（{reason_txt}）| 末误差 {float(err[-1]):.3f} m "
                  f"| 峰值误差 {float(err.max()):.3f} m", flush=True)
        else:
            print(f"{_pad('episode', 10)}: seed {ep_seed} | {fault_txt} | target {ep['target'].tolist()}", flush=True)
            print(f"{_pad('result', 10)}: {steps} steps ({reason_txt}) | final error {float(err[-1]):.3f} m "
                  f"| peak error {float(err.max()):.3f} m", flush=True)
        print(flush=True)

        # live=True 打开 PyBullet 窗口；--record 则只写 GIF 不开窗
        gif = Path(record) if record else None
        run_replay(
            ep, drawing_config(config, env), live=gif is None, speed=speed,
            camera_distance=camera_distance, camera_yaw=camera_yaw,
            camera_pitch=camera_pitch, rotor_rps=rotor_rps, loop=loop,
            gif_path=gif, width=800, height=450,
        )
    finally:
        try:
            env.close()
        except Exception:  # noqa: BLE001 - closing is best effort
            pass


# ------------------------------------------------------------------ CLI / menu
def _disp_width(text: str) -> int:
    # 显示宽度：中文/全角字符算 2 列，用来对齐菜单表格
    import unicodedata

    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _disp_width(text))


def _field(preset: dict, name: str, lang: str) -> str:
    # 取预设字段：中文模式下优先 xxx_zh，没有就退回英文
    if lang == "zh":
        return preset.get(name + "_zh", preset[name])
    return preset[name]


def _print_menu(lang: str = "en") -> None:
    # 打印菜单：lang = "en"（默认，界面英文，可直接展示给导师）/ "zh"（中文）
    zh = lang == "zh"
    print("\n" + "=" * 100)
    if zh:
        print("MECH4429 A03 — 现场仿真演示")
        print("每次运行都会加载保存的策略，现场跑一回合确定性评估（seed 100000），再用 PyBullet 窗口画出来。")
        print("=" * 100)
        print(f"{'#':>3}  {_pad('演示', 58)} checkpoint")
    else:
        print("MECH4429 A03 — live simulation demo")
        print("Each run evaluates the saved policy for one deterministic episode (seed 100000), "
              "then draws it in PyBullet.")
        print("=" * 100)
        print(f"{'#':>3}  {_pad('demo', 58)} checkpoint")
    for i, p in enumerate(PRESETS, start=1):
        print(f"{i:>3}  {_pad(_field(p, 'title', lang), 58)} {Path(p['checkpoint']).name}")
        print(f"       -> {_field(p, 'note', lang)}")
        if p.get("overrides"):
            print(f"       -> --set {' --set '.join(p['overrides'])}")
    print("-" * 100)
    if zh:
        print("输入编号运行；编号后可跟 路径=值 覆盖参数（值里不要有空格），例如：")
        print("       2 faults.fixed.failure_time_s=4.0      （或：14  /  1 env.gpd_physics=pyb_drag）")
        print("列表值不要带空格：env.target_position=[0.5,0.0,1.0]")
        print("键名同 configs/base.yaml（faults.*、env.*、reset.*、termination.*、reward.*、observation.*）。")
        print("lang en 切到英文 · q 退出。")
    else:
        print("Type a number to run it, optionally followed by path=value overrides, e.g.")
        print("       2 faults.fixed.failure_time_s=4.0      (or: 14  /  1 env.gpd_physics=pyb_drag)")
        print("List values without spaces: env.target_position=[0.5,0.0,1.0]")
        print("Keys are the ones in configs/base.yaml (faults.*, env.*, reset.*, termination.*, reward.*, observation.*).")
        print("lang zh — switch to Chinese · q to quit.")


def _run_preset(preset: dict, extra: list[str], ns: argparse.Namespace, lang: str = "en") -> None:
    # 相机距离优先级：命令行 --camera-distance > 预设 zoom；--auto-camera 强制自动取景
    distance = ns.camera_distance if ns.camera_distance is not None else preset.get("zoom")
    if ns.auto_camera:
        distance = None
    run_one(
        preset["checkpoint"], [*preset.get("overrides", []), *extra],
        episode=ns.episode, seed=ns.seed, speed=ns.speed, loop=ns.loop,
        camera_distance=distance,
        camera_yaw=50.0 if ns.camera_yaw is None else ns.camera_yaw,
        camera_pitch=-22.0 if ns.camera_pitch is None else ns.camera_pitch,
        rotor_rps=3.0 if ns.rotor_rps is None else ns.rotor_rps,
        record=ns.record, lang=lang,
    )


def _menu(ns: argparse.Namespace) -> int:
    # 交互菜单：空行重印；q 退出；zh / en（或 lang zh / lang en）切换语言；“编号 [路径=值 ...]” 运行预设
    lang = ns.lang
    while True:
        _print_menu(lang)
        try:
            line = input("\nDemo> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not line:
            continue
        low = line.lower()
        if low in ("q", "quit", "exit"):
            return 0
        if low in ("zh", "cn", "中文", "chinese"):
            lang = "zh"
            continue
        if low in ("en", "english", "英文"):
            lang = "en"
            continue
        if low.startswith("lang "):
            target = low.split(None, 1)[1].strip()
            if target in ("zh", "cn", "中文", "chinese"):
                lang = "zh"
            elif target in ("en", "english", "英文"):
                lang = "en"
            else:
                print("  unknown language; use 'lang zh' or 'lang en'" if lang == "en"
                      else "  不认识的语言；请用 lang zh 或 lang en")
            continue
        tokens = line.split()
        head, extra = tokens[0], tokens[1:]
        if not head.isdigit() or not 1 <= int(head) <= len(PRESETS):
            print("  enter a number from the list (optionally followed by path=value), or q to quit"
                  if lang == "en" else "  请输入列表里的编号（后面可选跟 路径=值），或 q 退出")
            continue
        preset = PRESETS[int(head) - 1]
        try:
            _run_preset(preset, extra, ns, lang)
        except Exception as exc:  # noqa: BLE001 - keep the menu alive
            if lang == "zh":
                print(f"  运行 '{preset['key']}' 失败：{type(exc).__name__}: {exc}")
            else:
                print(f"  could not run '{preset['key']}': {type(exc).__name__}: {exc}")


def main() -> int:
    # 命令行入口：--list 列预设；--demo / --checkpoint 非交互跑一次；否则进入交互菜单
    parser = argparse.ArgumentParser(
        description="MECH4429 A03 live simulation demo (see the docstring at the top of the file).",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--list", action="store_true", help="print the presets and exit")
    parser.add_argument("--demo", metavar="KEY", help="run one preset non-interactively (see --list)")
    parser.add_argument("--checkpoint", metavar="PATH", help="run an arbitrary checkpoint directory or model.zip")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="PATH=VALUE",
                        help="override a config value for this run (repeatable), e.g. faults.fixed.rotor_id=2")
    parser.add_argument("--episode", type=int, default=0, help="evaluation episode index (seed = seed_start + n, default 0)")
    parser.add_argument("--seed", type=int, default=None, help="use this seed instead of an evaluation seed")
    parser.add_argument("--speed", type=float, default=1.0, help="playback speed (0.5 = slow motion)")
    parser.add_argument("--loop", action="store_true", help="replay until the window is closed")
    parser.add_argument("--camera-distance", type=float, default=None,
                        help="fixed camera distance in m (default: the preset's zoom, or auto-fit)")
    parser.add_argument("--auto-camera", action="store_true", help="force auto-fit camera (ignore the preset zoom)")
    parser.add_argument("--camera-yaw", type=float, default=None)
    parser.add_argument("--camera-pitch", type=float, default=None)
    parser.add_argument("--rotor-rps", type=float, default=None, help="cosmetic rotor speed at full command")
    parser.add_argument("--record", default=None, metavar="GIF", help="write a GIF here instead of opening a window")
    parser.add_argument("--lang", choices=("en", "zh"), default="en",
                        help="menu / output language: en (default) or zh（菜单与输出语言，默认英文）")
    ns = parser.parse_args()

    if ns.list:
        for p in PRESETS:
            print(f"{p['key']:<22} {_field(p, 'title', ns.lang)}")
        return 0

    _ensure_project_env()

    if ns.demo:
        matches = [p for p in PRESETS if p["key"] == ns.demo]
        if not matches:
            if ns.demo.isdigit() and 1 <= int(ns.demo) <= len(PRESETS):
                matches = [PRESETS[int(ns.demo) - 1]]
            else:
                print(f"unknown demo {ns.demo!r}; use --list" if ns.lang == "en"
                      else f"未知预设 {ns.demo!r}；用 --list 查看")
                return 2
        _run_preset(matches[0], list(ns.overrides), ns, ns.lang)
        return 0

    if ns.checkpoint:
        distance = ns.camera_distance
        if ns.auto_camera:
            distance = None
        run_one(
            ns.checkpoint, list(ns.overrides), episode=ns.episode, seed=ns.seed,
            speed=ns.speed, loop=ns.loop, camera_distance=distance,
            camera_yaw=50.0 if ns.camera_yaw is None else ns.camera_yaw,
            camera_pitch=-22.0 if ns.camera_pitch is None else ns.camera_pitch,
            rotor_rps=3.0 if ns.rotor_rps is None else ns.rotor_rps, record=ns.record,
            lang=ns.lang,
        )
        return 0

    return _menu(ns)


if __name__ == "__main__":
    raise SystemExit(main())
