# -*- coding: utf-8 -*-
"""步态体检：给定步态和前进/后退指令，量 4 秒内的位移、倾角、最低高度。

用法: python gait_eval.py
"""
import numpy as np
import mujoco

from play_go2 import GAITS, KP, KD, SCENE_DIR


def roll_pitch(quat):
    w, x, y, z = quat
    roll = np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = np.arcsin(np.clip(2 * (w * y - z * x), -1, 1))
    return np.degrees(roll), np.degrees(pitch)


def run(gait="trot", vx_cmd=1.0, seconds=4.0):
    model = mujoco.MjModel.from_xml_path(rf"{SCENE_DIR}\scene_flat.xml")
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    home0 = data.qpos[7:].copy()
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    dt = model.opt.timestep
    n_sub = max(1, int(0.005 / dt))
    ph_off, at, ac, fq, co = GAITS[gait]

    phase = 0.0
    vx = 0.0
    start = data.qpos[:3].copy()
    min_z, max_rp = 9.9, 0.0

    for _ in range(int(seconds / dt)):
        vx += np.clip(vx_cmd - vx, -0.04, 0.04)
        speed = min(1.0, abs(vx))
        # 相位永远是往前推进的；后退靠把髋摆动取反（与 play_go2.py 一致）。
        # 倒放相位对对称步态无效：腿在动，推力方向不变。
        dirn = -1.0 if vx < -0.02 else 1.0
        if gait == "pronk":      # 原地起跳，反向会翻车，与 play_go2.py 一致
            dirn = 1.0
        phase += 2 * np.pi * fq * dt * n_sub

        for _ in range(n_sub):
            target = home0.copy()
            for leg in range(4):
                s = np.sin(phase + ph_off[leg])
                target[leg * 3 + 1] += at * speed * s * dirn
                target[leg * 3 + 2] -= ac * speed * np.sin(
                    phase + ph_off[leg] + co)
            q = data.qpos[7:]
            dq = data.qvel[6:]
            data.ctrl[:] = np.clip(
                data.qfrc_bias[6:] + KP * (target - q) - KD * dq, lo, hi)
            mujoco.mj_step(model, data)

        min_z = min(min_z, float(data.qpos[2]))
        r, p = roll_pitch(data.qpos[3:7])
        max_rp = max(max_rp, abs(r), abs(p))

    return dict(dx=float(data.qpos[0] - start[0]),
                dy=float(data.qpos[1] - start[1]),
                min_z=min_z, max_rp=max_rp)


if __name__ == "__main__":
    print(f"{'步态':<7}{'指令':<8}{'dx':>8}{'dy':>8}{'minz':>7}{'最大倾角':>9}")
    for g in ("trot", "walk", "bound", "pronk"):
        for cmd, tag in ((+1.0, "前进"), (-1.0, "后退")):
            r = run(g, cmd)
            flag = "  ← 摔" if r["min_z"] < 0.15 else ""
            print(f"{g:<7}{tag:<8}{r['dx']:>8.2f}{r['dy']:>8.2f}"
                  f"{r['min_z']:>7.3f}{r['max_rp']:>8.1f}°{flag}")
