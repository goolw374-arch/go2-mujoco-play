# -*- coding: utf-8 -*-
"""离屏渲染演示 GIF（不开窗口，服务器/无头也能跑）。

用法：
    python src/render_demo.py --env flat --out docs/demo.gif
    python src/render_demo.py --env stairs --out docs/stairs.gif

原理：和 play_go2.py 用同一套控制律（PD + 重力前馈 + 正弦步态），
只是把 mujoco.viewer 换成 mujoco.Renderer 逐帧采样，最后用 Pillow 拼 GIF。
"""
import argparse
import os

import mujoco
import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

KP, KD = 100.0, 3.0
# 相位偏移(FL,FR,RL,RR), 大腿振幅, 小腿振幅, 频率, 小腿相位超前
GAITS = {
    "trot":  (np.array([0.0, np.pi, np.pi, 0.0]), 0.35, 0.20, 2.5, 0.6),
    "walk":  (np.array([0.0, np.pi, 1.5 * np.pi, 0.5 * np.pi]), 0.30, 0.18, 1.6, 0.4),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env", default="flat")
    ap.add_argument("--gait", default="trot")
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "demo.gif"))
    ap.add_argument("--seconds", type=float, default=8.0)
    ap.add_argument("--fps", type=int, default=12)
    ap.add_argument("--width", type=int, default=480)
    ap.add_argument("--height", type=int, default=300)
    ap.add_argument("--vx", type=float, default=0.8, help="前进速度目标")
    ap.add_argument("--turn-at", type=float, default=-1.0, help="第几秒开始左转，负数=不转")
    ap.add_argument("--png", default="", help="额外存一张中间时刻的静帧 PNG（给 README 用）")
    ap.add_argument("--png-at", type=float, default=0.7, help="静帧取整段动画的第几成")
    ap.add_argument("--amp-thigh", type=float, default=None, help="覆盖大腿振幅")
    ap.add_argument("--amp-calf", type=float, default=None, help="覆盖小腿振幅")
    ap.add_argument("--freq", type=float, default=None, help="覆盖步频 Hz")
    ap.add_argument("--calf-lead", type=float, default=None, help="覆盖小腿相位超前")
    args = ap.parse_args()

    model = mujoco.MjModel.from_xml_path(os.path.join(ROOT, f"scene_{args.env}.xml"))
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    home0 = data.qpos[7:].copy()
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    dt = model.opt.timestep
    n_sub = max(1, int(0.005 / dt))
    ph_off, at, ac, fq, co = GAITS[args.gait]
    at = args.amp_thigh if args.amp_thigh is not None else at
    ac = args.amp_calf if args.amp_calf is not None else ac
    fq = args.freq if args.freq is not None else fq
    co = args.calf_lead if args.calf_lead is not None else co

    renderer = mujoco.Renderer(model, args.height, args.width)
    cam = mujoco.MjvCamera()
    cam.lookat[:] = data.qpos[:3]
    cam.distance = 1.9
    cam.elevation = -14
    cam.azimuth = 135

    cap_every = max(1, int(round((1.0 / args.fps) / (dt * n_sub))))
    total_steps = int(args.seconds / (dt * n_sub))
    frames = []
    phase = 0.0
    x0 = float(data.qpos[0])
    z_min = 9.9

    for step in range(total_steps):
        t = step * dt * n_sub
        vx = 0.0 if t < 0.8 else args.vx          # 先站 0.8 s 再起步
        wz = 0.6 if (args.turn_at > 0 and t > args.turn_at) else 0.0

        target = home0.copy()
        if vx != 0.0 or wz != 0.0:
            # 只有真的给转向指令时才闭环纠偏；直行时 turn 必须为 0，
            # 否则航向漂移会被当成"要转向"，左右步幅不一致，上台阶必摔。
            if abs(wz) > 1e-6:
                yaw_rate = float(data.qvel[5])
                turn = float(np.clip(1.2 * (wz - yaw_rate), -1.0, 1.0))
            else:
                turn = 0.0
            dirn = -1.0 if vx < -0.02 else 1.0
            speed = min(1.0, abs(vx))
            eff = max(speed, 0.55 * abs(turn))
            for leg in range(4):
                s = np.sin(phase + ph_off[leg])
                sgn = 1.0 if leg in (0, 2) else -1.0
                scale = 1.0 + 0.55 * turn * sgn
                target[leg * 3 + 1] += at * eff * s * dirn * scale
                target[leg * 3 + 2] -= ac * eff * np.sin(phase + ph_off[leg] + co) * scale
            phase += 2 * np.pi * fq * dt * n_sub

        for _ in range(n_sub):
            q = data.qpos[7:]
            dq = data.qvel[6:]
            data.ctrl[:] = np.clip(data.qfrc_bias[6:] + KP * (target - q) - KD * dq, lo, hi)
            mujoco.mj_step(model, data)

        z_min = min(z_min, float(data.qpos[2]))
        cam.lookat[:] += 0.25 * (data.qpos[:3] - cam.lookat[:])

        if step % cap_every == 0:
            renderer.update_scene(data, cam)
            frames.append(Image.fromarray(renderer.render()))

    renderer.close()
    if not frames:
        raise SystemExit("没有采到帧")

    frames[0].save(
        args.out,
        save_all=True,
        append_images=frames[1:],
        duration=int(1000 / args.fps),
        loop=0,
        optimize=True,
    )
    dx = float(data.qpos[0]) - x0
    size_mb = os.path.getsize(args.out) / 1e6
    print(f"帧数 {len(frames)}  时长 {len(frames)/args.fps:.1f}s  大小 {size_mb:.2f} MB")
    print(f"位移 dx={dx:+.3f} m  最低 z={z_min:.3f}  文件 {args.out}")

    if args.png:
        os.makedirs(os.path.dirname(os.path.abspath(args.png)), exist_ok=True)
        frames[min(len(frames) - 1, int(len(frames) * args.png_at))].save(args.png)
        print(f"静帧 {args.png}")


if __name__ == "__main__":
    main()
