#!/usr/bin/env python
"""冒烟测试：逐个加载四个场景，跑 200 步物理，确认模型/地形/资产路径都对。

用途：改完 xml 或换机器后，先跑这个，比开窗口快。
    python src/check_scenes.py
"""
import os
import sys

import mujoco
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAMES = ["flat", "rough", "stairs", "slope"]


def main():
    ok = True
    for name in NAMES:
        path = os.path.join(ROOT, f"scene_{name}.xml")
        try:
            model = mujoco.MjModel.from_xml_path(path)
            data = mujoco.MjData(model)
            mujoco.mj_resetDataKeyframe(model, data, 0)
            mujoco.mj_forward(model, data)
            for _ in range(200):
                mujoco.mj_step(model, data)
            z = float(data.qpos[2])
            flag = "OK " if 0.0 < z < 1.0 else "BAD"
            if flag == "BAD":
                ok = False
            print(f"[{flag}] {name:6s} ngeom={model.ngeom:3d} z={z:+.3f}")
        except Exception as exc:  # noqa: BLE001
            ok = False
            print(f"[ERR] {name:6s} {type(exc).__name__}: {exc}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
