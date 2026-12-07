# Go2 MuJoCo 交互仿真：手写步态 + 键盘操控 + 四种地形

不依赖任何训练权重，用 **PD 控制 + 重力前馈 + 正弦步态** 让宇树 Go2 在 MuJoCo 里站起来、走起来、能转身、能退后，并且能在平地 / 崎岖 / 台阶 / 斜坡上跑。

27 秒实机录屏（键盘实时操作，不是预录动画）：站立 → trot 前进 → walk → bound → pronk → 后退 → 左转 / 右转 → 蹲低 / 站高 → 复位。

https://github.com/user-attachments/assets/dd94df6b-9147-40d3-9992-6f52ce72f644

![trot 行进](docs/demo.gif)

*平地上 trot：6 s 前进 3.04 m，机身高度稳定在 0.26 m（`src/render_demo.py` 离屏渲染，不是录屏）。*

![站立](docs/mujoco-stand.png)

## 用途声明

这个仓库是我自己的**学习记录**——照着论文、官方代码和课程手册一行行读、一行行改出来的，用来证明"我确实亲手做过"，不是做产品。

- **不要拿去赚钱**：不要用于付费代做、课程作业代写、打包售卖、收费培训或以任何形式收费转售（见 [LICENSE](LICENSE) 末尾的 Commons Clause 条款）。
- **欢迎引用**：转载、教学、写文章、自己学着用都没问题，注明出处和本仓库链接即可。
- **别人的东西不是我授权**：Go2 模型来自 MuJoCo Menagerie（BSD-3，宇树科技），授权见 [NOTICE](NOTICE)；这些文件不受上面的 Commons Clause 约束。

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
| 地形 | ✅ 四种 | 平地 3.1 m/4 s；台阶默认参数会被第一级挡住，**频率提到 3.2 Hz 后可爬完 8 级**（10 s 前进 2.31 m）；斜坡前倾 |
| 键盘控制 | ✅ | W/S/A/D + 空格锁 + 1-4 切步态 + Q/E 蹲站 |

![上台阶段](docs/figures/stairs-walk.png)

*台阶：8 级、5 cm 高 / 32 cm 深。trot(2.5 Hz) 会被第一级挡住，提到 3.2 Hz 才爬得上去 —— 这组参数是扫出来的，不是调出来的。*

另有 [docs/stairs.gif](docs/stairs.gif)（10 s 爬完 8 级全过程，3.4 MB）。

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
│   ├── render_demo.py      # 离屏渲染 demo.gif / 台阶静帧（不需要窗口）
│   └── make_scenes.py      # 生成四个场景 xml
├── assets/                 # 17 个网格文件（28 MB，来自 MuJoCo Menagerie）
├── NOTICE                  # Go2 模型的 BSD-3 许可与来源说明
└── docs/
    ├── design.md           # 设计说明：参数表、控制律、三条踩坑规则、局限
    ├── demo.gif            # 平地 trot 演示（2.6 MB）
    ├── stairs.gif          # 台阶演示（3.4 MB）
    ├── mujoco-stand.png
    ├── mujoco-stairs.png
    ├── 控制回路.png
    └── figures/
        ├── trot-walk.png   # demo.gif 的静帧
        └── stairs-walk.png # 台阶攀爬静帧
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

完整参数表、每一条规则的实测数据和踩过的坑，见 **[docs/design.md](docs/design.md)**。

## 已知问题

1. **bound/pronk 观感差**：bound 前后腿不同步，pronk 在后退时会翻（已加守卫 `if gait == "pronk": dirn = 1.0`，但只是兜底）
2. **没有感知**：用的是固定参数步态，不会看高程图；台阶是靠"高频率硬吃 5 cm"上去的，换成 10 cm 就上不去
3. **纯 CPU 物理**：183 Hz 物理 / 显示限到 60 Hz，机器人走快了相机跟不上
4. **没有 RL**：这是经典控制，不是学习出来的策略

## AI 使用说明

见 [AI_USAGE.md](AI_USAGE.md)。一句话：需求、验证、故障定位是我做的，Python 实现主要由 AI 生成。

## 参考

- 模型：https://github.com/google-deepmind/mujoco_menagerie/tree/main/unitree_go2
- 论文：Kordos et al., *LoComposition*, CoRL 2026（本仓库的步态思路来自其"能量最小化 → 步态自然涌现"的启发）


## 授权

见 [LICENSE](LICENSE)：**MIT + Commons Clause**——可以自由学习、修改、转载，但**不得售卖或以商用形式收费**（代做、打包卖、收费培训都算）。

`assets/`、`go2.xml`、`scene_*.xml` 里的 Go2 模型来自 MuJoCo Menagerie，按其 **BSD-3**（宇树科技版权）授权，见 [NOTICE](NOTICE)；这部分不受 Commons Clause 约束。
