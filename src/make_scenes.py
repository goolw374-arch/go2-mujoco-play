# -*- coding: utf-8 -*-
"""生成多种地形场景 XML：flat / rough / stairs / slope。"""
import os

import numpy as np
from PIL import Image

HERE = r"C:\普通对话\go2_play"
ASSETS = os.path.join(HERE, "assets")
os.makedirs(ASSETS, exist_ok=True)

HEAD = """<mujoco model="go2 {name}">
  <include file="go2.xml"/>

  <visual>
    <headlight diffuse="0.6 0.6 0.6" ambient="0.3 0.3 0.3" specular="0 0 0"/>
    <rgba haze="0.15 0.25 0.35 1"/>
    <global azimuth="-130" elevation="-20"/>
    <!-- 软件渲染优化：关阴影、关高光、减采样 -->
    <quality shadowsize="0" offsamples="0" numslices="4"/>
  </visual>

  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="512" height="3072"/>
    <texture type="2d" name="grid" builtin="checker" mark="edge" rgb1="0.2 0.3 0.4" rgb2="0.1 0.2 0.3"
      markrgb="0.8 0.8 0.8" width="300" height="300"/>
    <material name="grid" texture="grid" texuniform="true" texrepeat="5 5" reflectance="0.2"/>
    <material name="stepmat" rgba="0.55 0.6 0.68 1"/>
{extra_assets}  </asset>

  <worldbody>
    <light pos="0 0 1.5" dir="0 0 -1" directional="true"/>
"""

TAIL = """  </worldbody>
</mujoco>
"""


def write(name: str, body: str, extra_assets: str = ""):
    path = os.path.join(HERE, f"scene_{name}.xml")
    with open(path, "w", encoding="utf-8") as f:
        f.write(HEAD.format(name=name, extra_assets=extra_assets) + body + TAIL)
    print("wrote", path)


# ---------- 1) 平地 ----------
write("flat", '    <geom name="floor" size="0 0 0.05" type="plane" material="grid"/>\n')

# ---------- 2) 崎岖地形（高程图） ----------
rng = np.random.default_rng(7)
N = 256
# 平滑随机起伏（低通噪声）
base = rng.normal(0, 1, (N, N))
k = 9
kernel = np.ones((k, k)) / (k * k)
from numpy.lib.stride_tricks import sliding_window_view
pad = np.pad(base, k // 2, mode="reflect")
smooth = sliding_window_view(pad, (k, k)).mean(axis=(-1, -2))[:N, :N]
smooth = (smooth - smooth.min()) / (np.ptp(smooth) + 1e-9)
h = (smooth * 255).astype(np.uint8)
Image.fromarray(h, mode="L").save(os.path.join(ASSETS, "rough.png"))

write("rough",
      '    <geom name="terrain" type="hfield" hfield="rough" pos="0 0 0" material="grid"/>\n',
      '    <hfield name="rough" file="rough.png" size="6 6 0.045 0.02"/>\n')

# ---------- 3) 台阶 ----------
lines = []
n_steps = 8
rise, run = 0.05, 0.32
for i in range(n_steps):
    x = -(0.8 + i * run)          # 机器人朝 -x 走，台阶放在 -x 侧
    zc = (i + 1) * rise / 2
    lines.append(
        f'    <geom type="box" size="{run/2:.3f} 1.2 {zc:.3f}" pos="{x:.3f} 0 {zc:.3f}" material="stepmat"/>\n')
write("stairs",
      '    <geom name="floor" size="0 0 0.05" type="plane" material="grid"/>\n' + "".join(lines))

# ---------- 4) 斜坡（上方平台 + 12° 斜面） ----------
import math
ang = math.radians(12)
# 斜面：把 box 绕 y 轴旋转 -ang
qy = (math.cos(ang / 2), 0.0, math.sin(ang / 2), 0.0)   # w x y z：+ang 使 -x 端抬高
body = [f'    <geom name="floor" size="0 0 0.05" type="plane" material="grid"/>\n']
# 斜坡本体：长 3 m，从 x=-0.6 起向 -x 上升
L = 3.0
cx = -(0.6 + L / 2 * math.cos(ang))
cz = L / 2 * math.sin(ang)
body.append(
    f'    <geom type="box" size="{L/2:.3f} 1.2 0.05" pos="{cx:.3f} 0 {cz:.3f}" '
    f'quat="{qy[0]:.5f} {qy[1]:.5f} {qy[2]:.5f} {qy[3]:.5f}" material="stepmat"/>\n')
# 顶部平台
body.append(
    f'    <geom type="box" size="1.5 1.2 0.05" pos="{cx - L/2*math.cos(ang) - 1.5:.3f} 0 '
    f'{L*math.sin(ang):.3f}" material="stepmat"/>\n')
write("slope", "".join(body))
print("done")
