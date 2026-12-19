#!/usr/bin/env python3
"""MECH4429 A03 .

在下面「在这里改参数」一段里改好变量，
在终端运行 `python train_quadrotor.py`。

它做的事和命令行完全一样（同一个入口 `train.train_ppo`）：
    python -m train.train_ppo --config <CONFIG> --timesteps <TIMESTEPS> \
        --seed <SEED> --n-envs <N_ENVS> --device <DEVICE> --name <RUN_NAME> \
        [--set <OVERRIDES> ...]
如果当前 Python 没有项目依赖（torch / pybullet 等），会自动切到项目环境
（UAV_PYTHON → conda uav-g3 → Windows 便携环境 .scratch/gpd_win）。

训练产物：checkpoints/<RUN_NAME>/（model.zip、config.yaml、meta.json、logs/）
         results/<RUN_NAME>/learning_curve.png
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ══════════════════════════ 在这里改参数 ══════════════════════════
CONFIG = "configs/g3_hover.yaml"   # configs/g3_hover.yaml 名义悬停 / configs/g4_fixed_rotor1.yaml 固定断桨
RUN_NAME = "test_1"                # 运行名 → checkpoints/<RUN_NAME>/（重名不覆盖，自动加后缀）
SEED = 0                           # 训练种子
TIMESTEPS =4096 #1_000_000              # 训练步数（先试 4096 可在 ~20 秒内确认链路正常）
N_ENVS = 2                         # 并行环境数
DEVICE = "cpu"                     # 用 cpu（实测 GPU 更慢，数字也可复现）

# 额外覆盖配置（键名见 configs/base.yaml），一行一个 "路径=值"；不需要就留空列表
OVERRIDES = [
    "termination.crash_z=0.2",     # 报告里所有实验都用 crash_z=0.2（配置默认是 0.05）
    # "reward.position_error=3.0",   # 例：位置误差权重（奖励权重扫描）
    # "reward.alive=0.5",
    # "ppo.learning_rate=0.0001",
    # "faults.mode=random",          # 随机故障（下一步）
    # "faults.fixed.rotor_id=2",     # 改失效旋翼（R0 FR / R1 FL / R2 RL / R3 RR）
    # "observation.history_len=1",   # 输入消融
]

EVALUATE_AFTER = True              # 训练完自动跑 20 局确定性评估（eval.evaluate）
EVAL_EPISODES = 2                  # 自动评估的局数
REPLAY_AFTER = False               # 评估完是否打开 PyBullet 窗口看第 0 局（3D 回放）
# ══════════════════════════════════════════════════════════════════

_WINDOWS = os.name == "nt"
NEEDED = ("numpy", "gymnasium", "stable_baselines3", "torch", "pybullet")
REEXEC_MARKER = "TRAIN_QUADROTOR_REEXEC"


# ------------------------------------------------------------------ 项目环境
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
    # 清掉 PYTHONPATH（防 ROS 污染）；避免 torch / numpy 两套 OpenMP 冲突；子进程行缓冲
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    env["PYTHONUNBUFFERED"] = "1"
    if not str(DEVICE).lower().startswith("cuda"):
        env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _ensure_project_env() -> None:
    """当前解释器缺包时，用项目环境重新执行本脚本（子进程方式，保留退出码）。"""
    import importlib.util

    missing = [n for n in NEEDED if importlib.util.find_spec(n) is None]
    if not missing:
        return
    if os.environ.get(REEXEC_MARKER):
        raise SystemExit("train_quadrotor.py: still missing packages: " + ", ".join(missing))
    probe = "import " + ", ".join(NEEDED)
    for prefix in _candidates():
        if not Path(prefix[0]).exists():
            continue
        if subprocess.run(prefix + ["-c", probe], env=_clean_env(),
                          capture_output=True).returncode != 0:
            continue
        env = _clean_env()
        env[REEXEC_MARKER] = "1"
        print(f"[train_quadrotor] switching to {Path(prefix[0]).name}", flush=True)
        raise SystemExit(subprocess.run(
            prefix + [str(Path(__file__).resolve()), *sys.argv[1:]], env=env
        ).returncode)
    raise SystemExit(
        "train_quadrotor.py: no project environment found (tried UAV_PYTHON, conda uav-g3, "
        "and .scratch/gpd_win)."
    )


# ------------------------------------------------------------------ main
def main() -> int:
    _ensure_project_env()
    env = _clean_env()

    print("=" * 72)
    print("train_quadrotor.py — 训练设置")
    print("=" * 72)
    print(f"  CONFIG         : {CONFIG}")
    print(f"  RUN_NAME       : {RUN_NAME}")
    print(f"  SEED           : {SEED}")
    print(f"  TIMESTEPS      : {TIMESTEPS:,}")
    print(f"  N_ENVS         : {N_ENVS}")
    print(f"  DEVICE         : {DEVICE}")
    print(f"  OVERRIDES      : {OVERRIDES if OVERRIDES else '(none)'}")
    print(f"  EVALUATE_AFTER : {EVALUATE_AFTER} ({EVAL_EPISODES} episodes)")
    print(f"  REPLAY_AFTER   : {REPLAY_AFTER}")
    print(flush=True)

    cmd = [
        sys.executable, "-m", "train.train_ppo",
        "--config", CONFIG, "--name", RUN_NAME, "--seed", str(SEED),
        "--timesteps", str(TIMESTEPS), "--n-envs", str(N_ENVS), "--device", DEVICE,
    ]
    for item in OVERRIDES:
        cmd += ["--set", item]
    print("命令:", " ".join(cmd), "\n", flush=True)

    # 训练（边跑边打印；顺便从输出里抓出实际 run 名——重名时目录会加后缀）
    actual_name = None
    proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                            errors="replace", bufsize=1)
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        if line.startswith("run: "):
            actual_name = line[len("run: "):].strip()
    rc = proc.wait()
    if rc != 0:
        print(f"\n训练失败（退出码 {rc}）")
        return rc

    run_name = actual_name or RUN_NAME
    checkpoint_dir = f"checkpoints/{run_name}"
    print(f"\n训练完成：{checkpoint_dir}/model.zip")
    print(f"学习曲线：results/{run_name}/learning_curve.png")

    if EVALUATE_AFTER:
        print("\n" + "=" * 72)
        print(f"自动评估（{EVAL_EPISODES} 局，评估种子 100000 起）")
        print("=" * 72, flush=True)
        ev = [sys.executable, "-m", "eval.evaluate",
              "--checkpoint", checkpoint_dir, "--episodes", str(EVAL_EPISODES)]
        r = subprocess.run(ev, cwd=ROOT, env=env)
        if r.returncode != 0:
            print(f"\n评估失败（退出码 {r.returncode}）")
            return r.returncode
        print(f"评估结果：results/{run_name}/")

    if REPLAY_AFTER:
        print("\n打开 3D 回放（窗口里：Ctrl+左键旋转、滚轮缩放、空格暂停、q 退出）...", flush=True)
        subprocess.run([sys.executable, "run_demo.py", "--checkpoint", checkpoint_dir,
                        "--episode", "0"], cwd=ROOT, env=env)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
