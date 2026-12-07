# -*- coding: utf-8 -*-
"""在 MuJoCo 里试几组 trot 步态参数，看哪组能稳定往前走。"""
import itertools

import mujoco
import numpy as np

SCENE = r"C:\普通对话\go2_play\scene.xml"
KP, KD = 100.0, 3.0
DT = 0.002


def run(amp_t, amp_c, freq, calf_off, seconds=5.0):
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)

    lo, hi = m.actuator_ctrlrange[:, 0], m.actuator_ctrlrange[:, 1]
    base = d.qpos[7:].copy()
    # 腿序: FL FR RL RR；对角相位：FL+RR 同相，FR+RL 反相
    phase_off = np.array([0.0, np.pi, np.pi, 0.0])
    p0 = d.qpos[:3].copy()
    n = int(seconds / DT)
    t = 0.0
    for _ in range(n):
        ph = 2 * np.pi * freq * t
        target = base.copy()
        for leg in range(4):
            s = np.sin(ph + phase_off[leg])
            target[leg * 3 + 1] = base[leg * 3 + 1] + amp_t * s
            target[leg * 3 + 2] = base[leg * 3 + 2] - amp_c * np.sin(ph + phase_off[leg] + calf_off)
        q = d.qpos[7:]
        dq = d.qvel[6:]
        d.ctrl[:] = np.clip(d.qfrc_bias[6:] + KP * (target - q) - KD * dq, lo, hi)
        mujoco.mj_step(m, d)
        t += DT
    disp = d.qpos[:2] - p0[:2]
    return float(np.linalg.norm(disp)), float(d.qpos[2]), float(np.dot(d.qpos[3:7], [1, 0, 0, 0]))


print(f"{'amp_t':>6} {'amp_c':>6} {'freq':>5} {'off':>5} | {'dist(m)':>8} {'z':>6} {'upright':>8}")
best = None
for amp_t, amp_c, freq, off in itertools.product(
        [0.15, 0.25, 0.35], [0.2, 0.35, 0.5], [1.5, 2.0, 2.5], [0.3, 0.6]):
    dist, z, up = run(amp_t, amp_c, freq, off)
    flag = "  <==" if dist > 0.4 and z > 0.2 else ""
    if best is None or dist > best[0]:
        best = (dist, amp_t, amp_c, freq, off, z, up)
    print(f"{amp_t:6.2f} {amp_c:6.2f} {freq:5.1f} {off:5.1f} | {dist:8.3f} {z:6.3f} {up:8.3f}{flag}")

print("\nBEST:", best)
