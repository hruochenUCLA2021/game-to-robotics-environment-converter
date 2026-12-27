# Game-to-Robotics Environment Converter · 静态场景版

将已有的 Godot 4 游戏关卡导出为 MJCF 和 USD，让机器人在 MuJoCo 或 Isaac Sim 中行走。

**Go2 穿越 Sponza · 全程 1 分 36.72 秒**　[下载 1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-sponza-tour.mp4) · [实测路线](evidence/sponza-tour.png) · [离线播放器](media/README.md#follow-the-robot-on-the-map)

<picture>
  <source type="image/avif" srcset="media/go2-sponza-full.avif">
  <img src="media/go2-sponza-compact.webp" width="896" alt="Go2 从 Sponza 中庭出发，穿过两侧拱廊，再回到中庭。全程一个连续镜头。">
</picture>

这里从起步到停下完整播放一次。刷新页面可以重看，下载 MP4 后可以暂停和拖动进度条。

Go2 从中庭走进两侧拱廊，经过三次转弯，全程 **62.05 米**。MuJoCo 在转换后的单层场景里计算接触，Godot 在原场景中回放机身姿态和 12 个关节角。下载仓库后，打开 [media/tour.html](media/tour.html) 可同步查看位置、朝向和速度，也可以按章节跳转。[复现方法](media/README.md#run-the-physics-again) · [对照数据](evidence/sponza-tour-runs.csv)

这次使用 [rl_sar 提供的 HIMLoco 强化学习策略](https://github.com/fan-ziqi/rl_sar/tree/376d42c9b128f963ab08579762d5a216a976ce39/policy/go2/himloco)。路线预先选定，转向由仿真位姿反馈控制。早期的[直线短片](media/straight-walk.md)与下方门洞实验分别使用安柏瑞德航空大学[工程物理与推进实验室（EPPL）](https://github.com/eppl-erau-db/go2_rl_ws)的 v6 和 v5 平地策略。这些第三方策略都独立于宇树的原厂控制器。

[v0.1.0](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/tree/v0.1.0) 包含转换器、标尺工程、数值测试、启动脚本与地板实验摘要，不附带第三方地图、Godot 可执行文件、Isaac Sim、机器人资产、策略权重或原关卡完整轨迹。使用 Linux x86-64、Python 3.12 与 Godot 4.7 stable 验证过随包的标尺。建议使用隔离的 Python 环境。被导入的工程可能执行插件和脚本，请只处理可信副本。

## 验证自制标尺

先把 GODOT_BIN 指向本机 Godot 可执行文件的绝对路径。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export GODOT_BIN=/absolute/path/to/godot
source scripts/env.sh
scripts/godot.sh --path tests/fixture --import
python -m grec --project tests/fixture --scene res://metric.tscn --out example \
  --mode primitive-repair --route -1.9 0 0 0 3.8
python -m grec.audit example/model
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests
```

成功运行会得到 13 个形体，并通过宽 0.60 m 的直线走廊筛查。输出目录必须是新目录或空目录。默认静态快照不把主场景加入运行树。工程资源必须已导入。

## 导出已有地图

```bash
project=/absolute/path/to/imported-project
scripts/godot.sh --path "$project" --import
python -m grec --project "$project" --scene res://level.tscn --out converted --visuals
python -m grec.audit converted/model
python -m grec.merge converted/model merged
```

根据实际工程修改路径，若只需碰撞，去掉 `--visuals`。碰撞基于启用的第一静态层，按需设置 `--layer` 位掩码。用 `--frames` 允许运行程序化生成器。含 CSG 布尔运算的工程需要等待烘焙，正交且封闭的表面可按实体分解。无原始碰撞时可尝试 `--mode single-floor` 和 `--xy-bounds xmin ymin xmax ymax`，这仅生成一个高度层的障碍与支撑代理。

坐标为右手系、Z 向上，单位米，Godot (x,y,z) 转为 (x,−z,y)。`--roi` 接受 xmin ymin zmin xmax ymax zmax。`--route` 的五个数依次是起点 X、Y、地面 Z、航向角（度）和长度。可改用 `--suggest-route` 自动寻找单层直线，最长空地不保证与游戏目标有关。

| 产物 | 内容 |
|---|---|
| run.json | 源文件校验、设置、耗时、复核提示 |
| source/ | 工程快照，含节点、形状、三角网格与二进制缓冲区 |
| model/scene.xml、model/scene.usdc | MuJoCo MJCF 与 OpenUSD Physics 静态地图 |
| model/shapes.json、report.json、audit.json | 形体、源节点、跳过原因、落盘一致性 |
| model/route_check.json、samples.npz | 指定或请求建议路线时生成，含缺失点与支撑误差 |
| model/with_visuals.xml、with_visuals.usda | 可选基础色、纹理与三角网格。保留相邻目录和子层 |

`grec.merge` 用于检查可无孔合并的同层矩形盒，保留输入记录。请验证台阶、房间开口、边界与机器人实际步行。几何一致不能保证动力学一致。对非凸外壳、动态物体、复杂着色器、多楼层和未标注摩擦请单独审查。这个包仅用于仿真研究。

## 让 Go2 穿过导出的门洞

在仓库根目录运行以下命令。先核对[模型和策略的来源与使用条款](README.md#model-sources)。获取脚本只下载指定版本的机器人目录和策略目录。已有相同版本时可以跳过。模型与权重保存在本地，不随本仓库分发。

```bash
source scripts/env.sh
bash scripts/get_deck_inputs.sh
python -m research.prepare_policy
python -m research.walk example/model --out results/door-mujoco
```

可选的 Isaac Sim 测试需另备已配置好的 Isaac Sim 5.1 Python 环境。先留在转换器环境生成关节数据，再让脚本调用指定解释器。两端走同一条 3.8 米直线，采用同一份 Go2 v5 平地强化学习策略。控制器由仿真真值纠偏，未启用自主视觉导航。

```bash
python -m research.robot_spec
export ISAAC_PYTHON=/absolute/path/to/isaac-environment/bin/python
scripts/walk_isaac.sh example/model results/door-isaac
```

[门洞结果](evidence/doorway.csv)中，MuJoCo 3.9.0 和 Isaac Sim 5.1 CPU PhysX 均为 10/10 到达，仿真时间中位数分别为 6.16 秒与 5.24 秒。

## 复现地板分块对照

完成上面的策略准备后即可运行。该试验只需 MuJoCo 环境。测试两份平地策略、四种分块和每组十个初始扰动。代码检查结果是否与仓库中[逐次记录](evidence/trials.csv)一致。不同平台的浮点差异可能导致轨迹不同。

```bash
python -m research.deck_benchmark --out results/my-deck
python -m research.compare_deck evidence/trials.csv results/my-deck
```

![两份 Go2 策略在相同地板不同碰撞分块下的到达时间](evidence/trials.png)

在 1,536 块地板上，v5 在原时限内 1/10 到达，9 次超时，0 次跌倒。延长到 60 秒后有 9/10 到达。v6 在原时限内已经有 10/10 到达。v6 和延时均为看过原结果后追加的对照。上游部署脚本特别提醒 v5 的跳跃式步态。详见[实验说明](README.md#how-collision-partitions-affect-walking)。

作者为 Ruochen Hou。引用请使用 [CITATION.cff](CITATION.cff)。本版本尚未指定软件许可证。
