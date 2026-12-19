#!/usr/bin/env python3
"""MECH4429 A03 — one-click evaluation + replay launcher（一键评估与仿真回放）.

在下面「在这里改参数」一段里改好变量，然后在 VS Code 里对本文件点 ▶，
或在终端运行 `python eval_quadrotor.py`。

它做两件事（都是现成入口，这里只是把它们串起来）：
  1) 评估：python -m eval.evaluate --checkpoint <CHECKPOINT> --episodes <EPISODES>
     → 写 results/<run>/eval.json 等；打印每局存活 / RMSE / 末误差 / 回报
  2) 可选回放（REPLAY=True）：打开 PyBullet 窗口看第 REPLAY_EPISODE 局（现场跑一回合评估再画出来）。
     想改参数看效果就在 OVERRIDES 里加 "路径=值"（只作用于回放，不改磁盘文件）。

如果当前 Python 没有项目依赖（torch / pybullet 等），会自动切到项目环境
（UAV_PYTHON → conda uav-g3 → Windows 便携环境 .scratch/gpd_win）。
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

# ══════════════════════════ 在这里改参数 ══════════════════════════
CHECKPOINT = "checkpoints/g4_rotor1_cz020_2m"  # checkpoint 目录（或 model.zip 路径）；留空 "" = 用最近一次训练的
EPISODES = 20                                  # 评估局数（确定性，评估种子 100000 起，与训练不重叠）
SEED_START = None                              # None = 用配置里的 100000；否则填整数

REPLAY = True                                  # 评估完是否打开 PyBullet 窗口看一局
REPLAY_EPISODE = 0                             # 回放第几局（0 → 种子 100000）
REPLAY_CAMERA_DISTANCE = 0.5                   # 相机距离（米）；None = 自动框住整条轨迹（坠落/漂移用）
OVERRIDES: list[str] = [
    # 只作用于回放的 --set 覆盖（键名见 configs/base.yaml），例如：
    # "faults.fixed.failure_time_s=4.0",
    # "faults.fixed.rotor_id=2",
    # "env.target_position=[0.5,0.0,1.0]",
    # "env.gpd_physics=pyb_drag",
]
# ══════════════════════════════════════════════════════════════════

_WINDOWS = os.name == "nt"
NEEDED = ("numpy", "gymnasium", "stable_baselines3", "torch", "pybullet")
REEXEC_MARKER = "EVAL_QUADROTOR_REEXEC"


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
    env["CUDA_VISIBLE_DEVICES"] = ""
    return env


def _ensure_project_env() -> None:
    """当前解释器缺包时，用项目环境重新执行本脚本（子进程方式，保留退出码）。"""
    import importlib.util

    missing = [n for n in NEEDED if importlib.util.find_spec(n) is None]
    if not missing:
        return
    if os.environ.get(REEXEC_MARKER):
        raise SystemExit("eval_quadrotor.py: still missing packages: " + ", ".join(missing))
    probe = "import " + ", ".join(NEEDED)
    for prefix in _candidates():
        if not Path(prefix[0]).exists():
            continue
        if subprocess.run(prefix + ["-c", probe], env=_clean_env(),
                          capture_output=True).returncode != 0:
            continue
        env = _clean_env()
        env[REEXEC_MARKER] = "1"
        print(f"[eval_quadrotor] switching to {Path(prefix[0]).name}", flush=True)
        raise SystemExit(subprocess.run(
            prefix + [str(Path(__file__).resolve()), *sys.argv[1:]], env=env
        ).returncode)
    raise SystemExit(
        "eval_quadrotor.py: no project environment found (tried UAV_PYTHON, conda uav-g3, "
        "and .scratch/gpd_win)."
    )


# ------------------------------------------------------------------ 工具
def _latest_checkpoint() -> str:
    # CHECKPOINT 留空时：取 checkpoints/ 下最近修改过的 model.zip
    from datetime import datetime

    cands = list((ROOT / "checkpoints").glob("*/model.zip"))
    if not cands:
        raise SystemExit("checkpoints/ 下没有找到 model.zip —— 请先把 CHECKPOINT 填好")
    best = max(cands, key=lambda p: p.stat().st_mtime)
    print(f"[eval_quadrotor] 使用最近一次训练的 checkpoint: checkpoints/{best.parent.name}"
          f"（{datetime.fromtimestamp(best.stat().st_mtime):%Y-%m-%d %H:%M}）", flush=True)
    return f"checkpoints/{best.parent.name}"


# ------------------------------------------------------------------ main
def main() -> int:
    _ensure_project_env()
    env = _clean_env()

    checkpoint = (CHECKPOINT or "").strip() or _latest_checkpoint()
    ckpt_path = Path(checkpoint)
    if not ckpt_path.is_absolute():
        ckpt_path = ROOT / ckpt_path
    if not ckpt_path.exists():
        print(f"找不到 checkpoint: {checkpoint}")
        return 2
    run_name = ckpt_path.name if ckpt_path.is_dir() else ckpt_path.parent.name
    ckpt_arg = str(ckpt_path)

    print("=" * 72)
    print("eval_quadrotor.py — 评估与回放设置")
    print("=" * 72)
    print(f"  CHECKPOINT              : {checkpoint}  (run: {run_name})")
    print(f"  EPISODES                : {EPISODES}")
    print(f"  SEED_START              : {SEED_START if SEED_START is not None else '(config default: 100000)'}")
    print(f"  REPLAY                  : {REPLAY}  (episode {REPLAY_EPISODE}, camera_distance={REPLAY_CAMERA_DISTANCE})")
    print(f"  OVERRIDES (replay only) : {OVERRIDES if OVERRIDES else '(none)'}")
    print(flush=True)

    # 1) 评估
    ev = [sys.executable, "-m", "eval.evaluate",
          "--checkpoint", ckpt_arg, "--episodes", str(EPISODES)]
    if SEED_START is not None:
        ev += ["--seed-start", str(SEED_START)]
    print("命令:", " ".join(ev), "\n", flush=True)
    rc = subprocess.run(ev, cwd=ROOT, env=env).returncode
    if rc != 0:
        print(f"\n评估失败（退出码 {rc}）")
        return rc
    print(f"\n评估结果已写入 results/{run_name}/（eval.json 等）", flush=True)

    # 2) 回放（可选）
    if REPLAY:
        print("\n打开 3D 回放（窗口里：Ctrl+左键旋转、滚轮缩放、空格暂停、q 退出）...", flush=True)
        rp = [sys.executable, "run_demo.py", "--checkpoint", ckpt_arg,
              "--episode", str(REPLAY_EPISODE)]
        if REPLAY_CAMERA_DISTANCE is not None:
            rp += ["--camera-distance", str(REPLAY_CAMERA_DISTANCE)]
        for item in OVERRIDES:
            rp += ["--set", item]
        subprocess.run(rp, cwd=ROOT, env=env)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
