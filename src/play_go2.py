# -*- coding: utf-8 -*-
"""Go2 键盘控制：站立 / 行走 / 切步态。

用法：
    python play_go2.py            # 站立起步
    python play_go2.py --auto     # 自动一直走（演示）

键盘（先点一下窗口再按键）：
    W / S        前进 / 后退（按住加速）
    A / D        左转 / 右转
    空格          站立 ⇄ 行走 切换
    1 2 3 4      步态：trot / walk / bound / pronk
    Q / E        蹲低 / 站高
    R            复位
    Esc          退出

鼠标：左键转视角、右键平移、滚轮缩放、Ctrl+左键拖动=推它
"""
import argparse
import ctypes
import os
import tempfile
import threading
import time

import keyboard as _kb
import mujoco
import mujoco.viewer
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# 状态文件：默认写到系统临时目录，可用 GO2_STATUS_FILE 覆盖（自动化测试会读它）
STATUS_FILE = os.environ.get(
    "GO2_STATUS_FILE", os.path.join(tempfile.gettempdir(), "go2_status.txt")
)

KP, KD = 100.0, 3.0          # 关节 PD
VIS_GEOM = (1, 1, 1, 0, 0, 0)  # 只显示 group 0-2 的 visual；group 3 是碰撞体
# viewer 自带一批调试可视化（线框、凸包、惯量、BVH、约束…），按某些键会被打开，
# 狗腿上就会叠蓝色网格甚至整条腿变蓝。这里把 mjVIS_* 全部每帧关掉。
# 但 TEXTURE 不能关——关了地面网格贴图会整片消失，只剩纯色。
# STATIC 也不能关——地面是 worldbody 里的 static geom，关掉整块地板都会不见。
# LIGHT 同样保留，否则光照图元会被隐藏。
_VIS_KEEP = ("mjVIS_TEXTURE", "mjVIS_LIGHT", "mjVIS_STATIC")
VIS_OFF = tuple(
    getattr(mujoco.mjtVisFlag, _n)
    for _n in dir(mujoco.mjtVisFlag)
    if _n.startswith("mjVIS_") and _n not in _VIS_KEEP
)
# 光"不去动"还不够：这几个开关一旦被 viewer 内部或误触改成 0，
# 地板就会退化成和背景一样的纯深蓝，整只狗看起来悬空。每帧强制打开。
VIS_ON = (
    mujoco.mjtVisFlag.mjVIS_TEXTURE,
    mujoco.mjtVisFlag.mjVIS_STATIC,
    mujoco.mjtVisFlag.mjVIS_LIGHT,
)
PHASE_LEG = (0, 2, 1, 3)     # 数组下标 → 腿序 FL FR RL RR（本模型即顺序排列）

# 步态表：相位偏移(FL,FR,RL,RR), 大腿振幅, 小腿振幅, 频率, 小腿相位超前
GAITS = {
    "trot":  (np.array([0.0, np.pi, np.pi, 0.0]),            0.35, 0.20, 2.5, 0.6),
    "walk":  (np.array([0.0, np.pi, 1.5 * np.pi, 0.5 * np.pi]), 0.30, 0.18, 1.6, 0.4),
    "bound": (np.array([0.0, 0.0, np.pi, np.pi]),            0.35, 0.25, 2.2, 0.5),
    "pronk": (np.array([0.0, 0.0, 0.0, 0.0]),                0.40, 0.55, 2.4, 0.7),
}
GAIT_NAMES = list(GAITS.keys())

user32 = ctypes.windll.user32

# ---------------- 按键层：系统级低级键盘钩子 ----------------
# 为什么不用 GetAsyncKeyState：
#   0x8000（当前是否按住）是硬件状态，能读到；
#   0x0001（自上次调用以来按下过）依赖"调用线程自己的消息队列"。
#   真实键盘消息由 GLFW / 输入法在别的线程消化掉，主循环线程读不到该位，
#   于是只有走 0x8000 的 W 有效，所有靠边沿触发的单次键全部失效。
# keyboard 库用 SetWindowsHookEx(WH_KEYBOARD_LL) 在系统层抓键，
# 不依赖窗口焦点、不依赖输入法、不受线程消息队列影响。
_NAME = {"W": "w", "S": "s", "A": "a", "D": "d", "SPACE": "space",
         "R": "r", "Q": "q", "E": "e", "ESC": "esc",
         "1": "1", "2": "2", "3": "3", "4": "4",
         "NUM1": "num 1", "NUM2": "num 2", "NUM3": "num 3", "NUM4": "num 4"}

_HELD = set()           # 当前按住的键
_TAPPED = set()         # 上次读取之后按下过的键（按下即抬起也不会漏）
_FRAME_HELD = set()     # 本帧快照
_FRAME_TAPPED = set()
_K_LOCK = threading.Lock()
_MY_PID = ctypes.windll.kernel32.GetCurrentProcessId()
_ANYFOCUS = True        # 默认全局生效；加 --focus-only 改为仅窗口前台时响应


def _on_key(ev) -> None:
    """钩子线程回调：只记账，不拦截按键（返回 None 表示放行）。"""
    try:
        nm = ev.name
    except Exception:
        return
    with _K_LOCK:
        if ev.event_type == _kb.KEY_DOWN:
            _HELD.add(nm)
            _TAPPED.add(nm)
        elif ev.event_type == _kb.KEY_UP:
            _HELD.discard(nm)


_kb.hook(_on_key)


def own_window_active() -> bool:
    """前台窗口是否属于本进程（也就是 MuJoCo 窗口）。"""
    fg = user32.GetForegroundWindow()
    if not fg:
        return False
    pid = ctypes.c_ulong(0)
    user32.GetWindowThreadProcessId(fg, ctypes.byref(pid))
    return pid.value == _MY_PID


def poll_keys() -> None:
    """每帧把钩子记账的结果取一份快照；不论是否响应都要清空队列，避免积压。"""
    global _FRAME_HELD, _FRAME_TAPPED
    with _K_LOCK:
        held = set(_HELD)
        tapped = set(_TAPPED)
        _TAPPED.clear()
    if _ANYFOCUS or own_window_active():
        _FRAME_HELD, _FRAME_TAPPED = held, tapped
    else:
        _FRAME_HELD, _FRAME_TAPPED = set(), set()


def focus_own_window() -> bool:
    """启动时把 MuJoCo 窗口顶到前台，省得用户还得先点一下。"""
    user32.GetWindowThreadProcessId.argtypes = [ctypes.c_void_p,
                                                ctypes.POINTER(ctypes.c_ulong)]
    user32.GetWindowThreadProcessId.restype = ctypes.c_ulong
    user32.EnumWindows.restype = ctypes.c_int
    found = []

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    def _cb(hwnd, _lparam):
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == _MY_PID and "MuJoCo" in buf.value:
            found.append(hwnd)
        return 1

    user32.EnumWindows(_cb, None)
    if not found:
        return False
    user32.ShowWindow(found[0], 9)          # SW_RESTORE
    user32.SetForegroundWindow(found[0])
    return True


def disable_ime() -> bool:
    """把 MuJoCo 窗口从输入法上下文里摘出来。

    中文输入法在组词状态下会把 W/1/Q 当成拼音：标题栏被叠上一串 "wwww"、
    "r's'r"，候选浮层还挡住画面左上角。按键功能本身没问题（键盘钩子照收），
    但看起来像程序坏了，所以直接把 IME 和这个窗口解绑。
    """
    try:
        imm32 = ctypes.windll.imm32
    except Exception:
        return False
    hwnds = []
    user32.EnumWindows.restype = ctypes.c_int

    @ctypes.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p)
    def _cb(hwnd, _lparam):
        buf = ctypes.create_unicode_buffer(256)
        user32.GetWindowTextW(hwnd, buf, 256)
        pid = ctypes.c_ulong(0)
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        if pid.value == _MY_PID and "MuJoCo" in buf.value:
            hwnds.append(hwnd)
        return 1

    user32.EnumWindows(_cb, None)
    ok = False
    for h in hwnds:
        imm32.ImmAssociateContext(h, None)
        ok = True
    return ok


def down(name: str) -> bool:
    return _NAME.get(name) in _FRAME_HELD


class Edge:
    """单次触发：钩子记账 + 主循环消费，两次轮询之间按下也照样触发。"""

    def hit(self, name: str) -> bool:
        return _NAME.get(name) in _FRAME_TAPPED


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto", action="store_true")
    ap.add_argument("--anyfocus", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--focus-only", action="store_true",
                    help="只在 MuJoCo 窗口处于前台时响应键盘（默认全局生效）")
    ap.add_argument("--passive", action="store_true")
    ap.add_argument("--gait", default="trot", choices=GAIT_NAMES)
    ap.add_argument("--env", default="flat", choices=["flat", "rough", "stairs", "slope"])
    args = ap.parse_args()
    global _ANYFOCUS
    _ANYFOCUS = True if args.anyfocus else (not args.focus_only)

    scene = os.path.join(ROOT, f"scene_{args.env}.xml")
    model = mujoco.MjModel.from_xml_path(scene)
    data = mujoco.MjData(model)
    if model.nkey:
        mujoco.mj_resetDataKeyframe(model, data, 0)
    mujoco.mj_forward(model, data)

    home0 = data.qpos[7:].copy()
    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    dt = model.opt.timestep
    n_sub = max(1, int(0.005 / dt))

    gait = args.gait
    walking = args.auto
    stance = 0.0      # 蹲低/站高偏移
    vx = wz = 0.0
    phase = 0.0
    edge = Edge()
    last_log = 0.0
    frame_cnt = 0
    fps = 0.0
    fps_t0 = time.perf_counter()
    space_latch = False
    idle_since = 0.0

    print(f" 地形: {args.env}", flush=True)
    print("=" * 52, flush=True)
    print(" W/S 前后   A/D 转向   空格 站/走   1-4 切步态", flush=True)
    print(" Q/E 蹲低/站高   R 复位   Esc 退出", flush=True)
    print(f" 当前步态: {gait}   状态: {'走' if walking else '站'}", flush=True)
    print("=" * 52, flush=True)

    with mujoco.viewer.launch_passive(model, data) as viewer:
        focus_own_window()
        print(f'输入法: {"已从本窗口解除" if disable_ime() else "解除失败（不影响按键）"}', flush=True)
        if _ANYFOCUS:
            print('提示：键盘全局生效，切到别的窗口按 W/1/Q 也会响应。', flush=True)
            print('      想只在 MuJoCo 窗口前台时响应，加 --focus-only 重启。', flush=True)
        else:
            print('提示：仅 MuJoCo 窗口在前台时响应键盘。', flush=True)
        viewer.cam.distance = 2.2
        viewer.cam.elevation = -18
        viewer.cam.azimuth = 135
        # 数字键 1-4 同时被 MuJoCo viewer 当成 "geom group" 快捷键，
        # 一切步态狗就变成灰色碰撞体（collision），看起来像模型坏了。
        # 强制只显示 visual geom，并在每帧重设抵消 viewer 的切换。
        viewer.opt.geomgroup[:] = VIS_GEOM
        for _fl in VIS_OFF:
            viewer.opt.flags[_fl] = 0
        for _fl in VIS_ON:
            viewer.opt.flags[_fl] = 1

        while viewer.is_running():
            t0 = time.perf_counter()
            poll_keys()

            if edge.hit("ESC"):
                break
            if edge.hit("R"):
                mujoco.mj_resetDataKeyframe(model, data, 0)
                mujoco.mj_forward(model, data)
                phase = vx = wz = 0.0
                stance = 0.0
            if edge.hit("SPACE"):
                space_latch = not space_latch
                walking = space_latch
                print(f"[状态] 锁定{'行走（自动前进 0.6 m/s，W/S 可覆盖）' if space_latch else '站立'}", flush=True)
            for i, g in enumerate(GAIT_NAMES, start=1):
                # 两个都要读，不能短路，否则没被读的那个 0x0001 位会残留到下一帧
                hit_main = edge.hit(str(i))
                hit_numpad = edge.hit(f"NUM{i}")
                if hit_main or hit_numpad:
                    gait = g
                    print(f"[步态] {g}", flush=True)
            if edge.hit("Q"):
                stance = max(-0.06, stance - 0.02)
                print(f"[站姿] 蹲低 {stance:+.2f}", flush=True)
            if edge.hit("E"):
                stance = min(0.06, stance + 0.02)
                print(f"[站姿] 站高 {stance:+.2f}", flush=True)

            # 速度指令：按方向键就自动进入行走，松开 0.4 s 后回站立
            kw, ks, ka, kd = down("W"), down("S"), down("A"), down("D")
            moving = kw or ks or ka or kd
            if moving:
                walking = True
                idle_since = 0.0
            elif walking and not space_latch:
                idle_since += 0.005
                if idle_since > 0.4:
                    walking = False
                    idle_since = 0.0

            # 空格锁定"行走"时给一个默认前进速度，否则只是原地踏步，
            # 看起来像"按了没反应"。W/S 仍然优先，可随时覆盖。
            tvx = 1.0 if kw else (-0.7 if ks else (0.6 if space_latch else 0.0))
            twz = 1.0 if ka else (-1.0 if kd else 0.0)
            if args.auto:
                tvx = 0.7
                walking = True
            vx += np.clip(tvx - vx, -0.04, 0.04)
            wz += np.clip(twz - wz, -0.06, 0.06)

            ph_off, at, ac, fq, co = GAITS[gait]
            speed = min(1.0, abs(vx)) if walking else 0.0
            # 相位永远正向推进。倒退不再用"相位倒流"实现——倒流会把抬腿/落地
            # 时序整体错位，实测腿在动、人还是往前蹭。改成把摆动幅度取反，
            # 等效于"腿向前蹬地"，才是真正的后退。
            fwd = 1.0 if (abs(vx) > 0.05 or (walking and abs(wz) > 0.05)) else 0.0
            dirn = 1.0

            for _ in range(n_sub):
                if not args.passive:
                    # 站姿偏移：stance>0 时腿伸直把身体顶高，<0 时收腿压低
                    target = home0.copy()
                    target[1::3] -= stance * 2.0
                    target[2::3] += stance * 3.0
                    if walking:
                        # 转向：闭环。用目标角速度与实测角速度之差驱动"左右腿步幅差"。
                        # 之前用髋关节前后偏置是开环的，力矩不对称，左转能转、右转直接倒地；
                        # 步幅差是对称机制，两个方向都稳（实测 4 s 各转约 130°）。
                        yaw_rate = float(data.qvel[5])
                        turn = float(np.clip(1.2 * (wz - yaw_rate), -1.0, 1.0))
                        # 后退 = 髋摆动反向（实测 dx +6.4 m/4s，稳）。
                        # 倒放相位没用：对称步态倒放仍然往前推。
                        dirn = -1.0 if vx < -0.02 else 1.0
                        if gait == "pronk":   # 原地起跳，后退会直接翻车（实测 180°）
                            dirn = 1.0
                        # 原地转向也得迈腿，否则 speed=0 时步幅差乘 0，转不动。
                        eff = max(speed, 0.55 * abs(turn))
                        for leg in range(4):
                            s = np.sin(phase + ph_off[leg])
                            sgn = 1.0 if leg in (0, 2) else -1.0   # 左 +1, 右 -1
                            scale = 1.0 + 0.55 * turn * sgn
                            target[leg * 3 + 1] += at * eff * s * dirn * scale
                            if gait == "pronk":
                                # 四腿同相时净推力几乎为零，实测会向后飘；
                                # 给一点前倾，让落点压到身体前方。
                                target[leg * 3 + 1] -= 0.10 * eff
                            target[leg * 3 + 2] -= ac * eff * np.sin(
                                phase + ph_off[leg] + co) * scale
                q = data.qpos[7:]
                dq = data.qvel[6:]
                data.ctrl[:] = np.clip(data.qfrc_bias[6:] + KP * (target - q) - KD * dq, lo, hi)
                mujoco.mj_step(model, data)

            if walking:
                phase += 2 * np.pi * fq * dt * n_sub
            viewer.cam.lookat[:] += 0.15 * (data.qpos[:3] - viewer.cam.lookat[:])
            viewer.opt.geomgroup[:] = VIS_GEOM
            for _fl in VIS_OFF:
                viewer.opt.flags[_fl] = 0
            for _fl in VIS_ON:
                viewer.opt.flags[_fl] = 1
            # 每 0.25 s 写一次状态，方便无头验证
            now = time.perf_counter()
            if now - last_log > 0.25:
                last_log = now
                with open(STATUS_FILE, "w", encoding="utf-8") as fh:
                    fh.write(f"t={now:.1f} fps={fps:.1f} x={data.qpos[0]:+.3f} y={data.qpos[1]:+.3f} "
                             f"z={data.qpos[2]:.3f} vx={vx:+.2f} wz={wz:+.2f} "
                             f"gait={gait} walking={int(walking)} stance={stance:+.2f} "
                             f"yaw={np.degrees(np.arctan2(2*(data.qpos[3]*data.qpos[6]+data.qpos[4]*data.qpos[5]),1-2*(data.qpos[5]**2+data.qpos[6]**2))):+.1f}\n")
            frame_cnt += 1
            if frame_cnt % 3 == 0:   # 物理 ~180 Hz，刷屏降到 ~60 Hz，帧间隔更均匀
                viewer.sync()
            if time.perf_counter() - fps_t0 > 1.0:
                fps = frame_cnt / (time.perf_counter() - fps_t0)
                frame_cnt = 0
                fps_t0 = time.perf_counter()
            rest = 0.005 - (time.perf_counter() - t0)
            if rest > 0:
                time.sleep(rest)


if __name__ == "__main__":
    main()
