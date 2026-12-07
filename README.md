# Go2 MuJoCo 交互仿真：手写步态 + 键盘操控 + 四种地形

不依赖任何训练权重，用 **PD 控制 + 重力前馈 + 正弦步态** 让宇树 Go2 在 MuJoCo 里站起来、走起来、能转身、能退后，并且能在平地 / 崎岖 / 台阶 / 斜坡上跑。

27 秒实机录屏（键盘实时操作，不是预录动画）：站立 → trot 前进 → walk → bound → pronk → 后退 → 左转 / 右转 → 蹲低 / 站高 → 复位。

https://github.com/user-attachments/assets/dd94df6b-9147-40d3-9992-6f52ce72f644

![站立](docs/mujoco-stand.png)

## 30 秒看懂

**做了什么**：不用任何训练权重，用 **PD 控制 + 重力前馈 + 正弦步态** 让 Go2 在 MuJoCo 里站起来、走、转、退，并且能在四种地形上跑。

**能到什么程度**：3 秒前进 2.3 m / 后退 0.75 m、原地转 34°、台阶能爬（抬升 34 cm）、平地不摔。

**为什么这么做**：训练要 24 GB 显存，本地只有 8 GB；先用确定性控制把模型、关节限位、PD 参数调明白，再谈学习策略。

## 控制回路

![控制回路](docs/控制回路.png)

键盘给目标速度 → 步态生成器出关节目标角 → PD + 重力前馈算力矩 → MuJoCo 物理步进 → 回读关节角与角速度进下一个周期。**没有神经网络**，全部是确定性控制。

## 为什么做这个

跑 Isaac Lab 训练要 24 GB 显存，本地只有 RTX 5060 Laptop 8 GB。所以先做一个**轻量的、可交互的**本地环境：

- 验证 Go2 的模型、关节限位、PD 参数是否合理
- 有一个能随时看、随时玩的东西（训练出来的策略看一次要走几分钟流程）
- 为后面接 RL 策略留接口

## 当前状态

| 能力 | 状态 | 实测 |
|---|---|---|
| 站起保持 | ✅ | z ≈ 0.263，漂移 < 1 cm |
| 前进 / 后退 | ✅ | 3 s 前进 2.3 m，后退 0.75 m |
| 原地转向 | ✅ | 3 s 约 34°（闭环 yaw 反馈） |
| trot / walk | ✅ | trot 最快 0.79 m/s |
| bound / pronk | ⚠️ 能用但观感差 | pronk 能腾空 15 cm，bound 前后腿不够同步 |
| 地形 | ✅ 四种 | 平地上 3.1 m/4s；台阶能爬（1.3 m，抬升 34 cm）；斜坡前倾 |
| 键盘控制 | ✅ | W/S/A/D + 空格锁 + 1-4 切步态 + Q/E 蹲站 |

![台阶](docs/mujoco-stairs.png)

## 项目结构

```
go2-mujoco-play/
├── README.md
├── ROADMAP.md              # 未完成事项与迭代计划
├── AI_USAGE.md
├── play.cmd                # 一键启动（纯 ASCII + CRLF，cmd 才认）
├── requirements.txt        # mujoco / mujoco-python-viewer / numpy / pillow
├── go2.xml                 # Go2 模型（来自 mujoco_menagerie，meshdir=assets）
├── scene_flat.xml          # 四种地形场景（必须和 go2.xml 同级，否则 meshdir 解析不到）
├── scene_rough.xml         # hfield 噪声 ±4.5 cm
├── scene_stairs.xml        # 8 级，5 cm 高 / 32 cm 深
├── scene_slope.xml         # 12° 斜坡
├── src/
│   ├── play_go2.py         # 主程序：控制器 + 键盘 + 相机 + 步态
│   ├── trot_search.py      # 54 组步态参数穷举，找最优
│   ├── gait_eval.py        # 无头评测：位移 / 最低高度 / 倾角
│   ├── check_scenes.py     # 冒烟测试：四个场景能否加载
│   └── make_scenes.py      # 生成四个场景 xml
├── assets/                 # 17 个网格文件（28 MB）
└── docs/
```

## 运行

```bash
pip install -r requirements.txt
python src/check_scenes.py               # 冒烟测试：四个场景能否加载（应全部 OK）
python src/play_go2.py --env flat        # 平地
python src/play_go2.py --env stairs      # 台阶
```

Windows 上双击 `play.cmd` 即可（它就是 `python -X utf8 src/play_go2.py %*`）。

**先点一下 MuJoCo 窗口**再按键（只有窗口在前台才响应键盘）。

| 键 | 作用 |
|---|---|
| W / S | 前进 / 后退（按住即走，松开 0.4 s 回站立） |
| A / D | 左转 / 右转（左右腿步幅差 + yaw 闭环） |
| 空格 | 锁定行走 / 站立 |
| 1 / 2 / 3 / 4 | trot / walk / bound / pronk |
| Q / E | 蹲低 / 站高 |
| R | 复位 |
| Esc | 退出 |

## 控制原理（三句话）

1. **PD + 重力前馈**：`tau = KP*(q_des-q) - KD*qd + qfrc_bias[6:]`，KP=100 / KD=3。前馈项不能省，否则腿会软。
2. **步态 = 正弦轨迹**：每条腿相位 `phase + ph_off[leg]`，髋关节摆 `at*sin()`、膝关节抬 `ac*sin()`，对角腿相差 π 就是 trot。
3. **方向靠符号**：后退不是"倒放相位"（对称步态倒放等于没变），是**把髋关节摆角取反**——`target[hip] *= dirn`。

## 已知问题

1. **bound/pronk 观感差**：bound 前后腿不同步，pronk 在后退时会翻（已加守卫 `if gait == "pronk": dirn = 1.0`，但只是兜底）
2. **没有感知**：用的是固定参数步态，不会看高程图，上台阶靠运气
3. **纯 CPU 物理**：183 Hz 物理 / 显示限到 60 Hz，机器人走快了相机跟不上
4. **没有 RL**：这是经典控制，不是学习出来的策略

## AI 使用说明

见 [AI_USAGE.md](AI_USAGE.md)。一句话：需求、验证、故障定位是我做的，Python 实现主要由 AI 生成。

## 参考

- 模型：https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2
- 论文：Kordos et al., *LoComposition*, CoRL 2026（本仓库的步态思路来自其"能量最小化 → 步态自然涌现"的启发）
