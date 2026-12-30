# Game-to-Robotics Environment Converter · 游戏环境到机器人仿真环境的转换工具

把游戏地图转为 **MuJoCo** 和 **Isaac Sim** 可加载的物理场景，让 Go2 在其中行走。

**CDMX Eagle · 沿运河行走 · 1 分 19.34 秒**　[下载 1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-cdmx.mp4) · [城市转换方法](CDMX.md)

<picture>
  <source type="image/avif" srcset="media/go2-cdmx.avif">
  <img src="media/go2-cdmx.webp" width="896" alt="Go2 沿特诺奇蒂特兰的运河行走，经过石板路上的陶罐、树木和码头。">
</picture>

Go2 沿运河走过 **58.8 米**。Isaac Sim 在转换后的街区计算机器人运动，原作 [CDMX Eagle](https://github.com/nim442/cdmx-eagle) 的 WebGPU 渲染器回放实测姿态。

**Sponza · 穿越庭院和拱廊 · 1 分 39.52 秒**　[下载 1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-sponza-symmetry.mp4) · [复现实验](WALKING.md#re-run-the-long-sponza-course)

<picture>
  <source type="image/avif" srcset="media/go2-sponza-symmetry.avif">
  <img src="media/go2-sponza-symmetry.webp" width="896" alt="Go2 在 Sponza 庭院转弯，穿过两侧拱廊后回到中庭。">
</picture>

Go2 绕过石柱，穿过两侧拱廊后返回中庭，全程 **61.64 米**。MuJoCo 在转换后的单层场景中计算接触，Godot 在原始 [Sponza 场景](https://github.com/Calinou/godot-sponza) 中回放机器人运动。

**Go2 · 楼梯上的足端接触 · 29.06 秒** &nbsp; [1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-stair-contact.mp4)

<picture>
  <source type="image/avif" srcset="media/go2-stair-contact.avif">
  <img src="media/go2-stair-contact.webp" width="896" alt="同一段楼梯，单凸包让 Go2 踩在斜面上，分块处理让脚踩到台阶。">
</picture>

四次都走到了楼上。**左列**的单凸包把[原始楼梯](https://github.com/snougo/Godot4-FPS-Controller/blob/749dad697406858eb826cdd9961f7a7fcd8b27cd/FPSController_Godot4/scene/map/playground.tscn)连成了斜面，**右列**保留了每级踏面。上排为 MuJoCo，下排为 Isaac Sim。黄点标出足端支撑接触。**0:16** 起，慢放对齐第 8 级台阶上左前脚的支撑时刻。

**Flowshot · 桥下汽车与多层住宅 · 55.76 秒** &nbsp; [1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-flowshot.mp4)

<picture>
  <source type="image/avif" srcset="media/go2-flowshot.avif">
  <img src="media/go2-flowshot.webp" width="896" alt="Go2 在错误导出中穿过汽车，修复后在车前受阻。第二段展示住宅二楼和三楼。">
</picture>

在 [Flowshot](https://github.com/dizmerly/flowshot/tree/24be0c1ef61d5580f7197e0734d69a3d1d4aeccd) 中，**左列**漏掉了汽车的碰撞层，**右列**保留了玩家会碰到的物体。**0:24** 起，单个凸包填满室内，分块后 Go2 能在二楼和三楼分别走完 6 米。右上角是 Godot 逐帧碰撞查询。下方两行是 MuJoCo 和 Isaac Sim 各自的动力学仿真，统一用 Godot 渲染。

**Blockout · 保留或忽略空气墙 · 12.22 秒**　[下载 1080p MP4](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/raw/refs/heads/main/media/go2-invisible-walls.mp4) · [试用空气墙开关](#选择是否保留空气墙)

<picture>
  <source type="image/avif" srcset="media/go2-invisible-walls.avif">
  <img src="media/go2-invisible-walls.webp" width="896" alt="左列保留空气墙，Go2 在黄线前停住。右列忽略空气墙，Go2 穿过黄线。上排为 MuJoCo，下排为 Isaac Sim。">
</picture>

黄虚线标出[原关卡](https://github.com/ComfyMitten/godot-3d-level-design-playground/blob/42463a073ae75dfc8f9361eb7d1e6920c1bcf82d/scenes/blockout_examples/example_blockout1.tscn#L695-L712)中看不见的世界边界。左列保留空气墙，右列忽略空气墙。MuJoCo 和 Isaac Sim 分别在同一条 5.76 米路线上运行 Go2，Godot 同步回放实测姿态。

五段预览均循环播放。第三方强化学习策略 `symmetry_v1_77k` 控制十二个关节，外层控制器按仿真位姿跟踪预设路线。[步态复核](WALKING.md) · [播放方法与来源](media/README.md)

[v0.1.0](https://github.com/hruochenUCLA2021/game-to-robotics-environment-converter/tree/v0.1.0) 包含转换器、标尺工程、数值测试、启动脚本与地板实验摘要，不附带第三方地图、Godot 可执行文件、Isaac Sim、机器人资产、策略权重或原关卡完整轨迹。使用 Linux x86-64、Python 3.12 与 Godot 4.7 stable 验证过随包的标尺。建议使用隔离的 Python 环境。被导入的工程可能执行插件和脚本，请只处理可信副本。

详见[静态导出说明](STATIC_SCENES.md)、[原生碰撞与材质](SCENE_FIDELITY.md)和[五图复核](evidence/scene-fidelity.md)。[首次对照](evidence/static-scenes.md)保留原始结果。以下命令针对当前开发版。已有的首页影片与引用版本保持不变。

## 选择是否保留空气墙

| 参数 | MJCF 和 USD 中的行为 |
|---|---|
| `--invisible-walls keep` | 保留所选碰撞层中的游戏边界。普通静态导出默认采用此设置 |
| `--invisible-walls ignore` | 忽略能识别的竖直世界边界和明确标记的墙。Go2 预设默认采用此设置 |
| `--ignore-wall Limits/East` | 只移除指定的碰撞形状。可以重复指定路径，其他墙保留 |

按下文完成环境配置后，用随附的[庭院](examples/ledge/yard.tscn)检查差异。地面、普通碰撞盒、可见围栏和拾取触发区保持不变。

```bash
scripts/godot.sh --path examples/ledge --import
python -m grec --project examples/ledge --scene res://yard.tscn \
    --preset go2 --invisible-walls keep --route 0 0 0 0 6 --out results/yard-keep
python -m grec --project examples/ledge --scene res://yard.tscn \
    --preset go2 --invisible-walls ignore --route 0 0 0 0 6 --out results/yard-ignore
python -m grec.passage --project examples/ledge --scene res://yard.tscn \
    --model results/yard-ignore/model --out results/yard-check --require-selected-open
```

保留时路线受阻，忽略后可通过。要只打开向东的出口，可以把整体开关换成 `--ignore-wall Limits/East --ignore-wall Panels/GameLimit`。路径相对于场景根节点。只接受启用的静态竖直边界或直立薄盒。也可以将确定的空气墙形状加入 `grec_invisible_wall` 组。地面、倾斜面和普通盒子不会仅因不可见而被移除。

`run.json` 记录选择，`model/report.json` 列出依据。保留生成的 `model/ignored_walls.json` 供复查。`passage.json` 顶层始终以未修改的 Godot 为参考，`after_wall_filter` 单独对照临时关闭相同墙体的场景。附加 `--isaac-python /path/to/isaac/bin/python` 可实测 Isaac Sim。打开边界后仍需检查墙外支撑和建筑碰撞。[详细规则与姿态检查](STATIC_SCENES.md#invisible-walls-and-passage-checks)

先看是否受阻，再解释测高数据。庭院的 `Panels/GameLimit` 盒子中心位于墙内，三个引擎都会判为受阻。PhysX 从盒内发出的射线可能返回零距离，对应报告里的 0.18 米偏移。这个读数不代表地板上有台阶。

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

只拿模型时无需指定地面、角色或路线。普通导出不会为机器人寻找行走面。导入、实例化和原生查询都有可能执行工程代码，请只用可信工程。

```bash
project=/absolute/path/to/imported-project
scripts/godot.sh --path "$project" --import
python -m grec --project "$project" --scene res://level.tscn --out converted
python -m grec.audit converted/model
```

默认按位掩码 1 选择启用的静态碰撞。添加 `--visuals` 可附带可见网格、基础色和支持的纹理。使用 `--layer` 选择其他碰撞层。坐标单位是米，Godot 的 (x, y, z) 变成 (x, −z, y)。`--roi xmin ymin zmin xmax ymax zmax` 选择与范围相交的形体。单个形体不会按边界切断。物理场景重力为 9.81 m/s²，未指定的摩擦系数默认 0.8。游戏自定义重力、反弹、完整碰撞掩码矩阵、动态对象和复杂着色器需要单独处理。

- **默认 `--mode layered`** 保留基本体，读取 GridMap 单元的模型、形状、独立变换与碰撞层。对封闭的正交结构和适合分层的网格尝试保留开口。对可验证的缓坡规则网格保留格点高度、对角线和缺口。每个水平坐标最多校正 6 mm，且不得超过网格间距的 5%。每块记录最大平面位移。无法可靠拆分的凹面可能回退为凸包并在报告中提示。
- **开放曲面被封住** 时，另建输出目录尝试 `--mode surface`。非规则开放面生成总厚 4 mm 的薄片，尽量合并共面区域。单连通片最多处理 12,000 个三角面，最多生成 4,096 个薄片。超出限制会报告缺项。精细模式有额外计算开销。
- **足端穿过薄面** 时，可在 `surface` 模式额外使用 `--support-depth-mm 20`。只对正面近似向上的开放面，从拟合表面向下加厚。桥下、低顶通道和紧邻的下层可能因此变窄，需要复测。20 mm 是一组 Go2 试验参数。
- **凸分解对照** 可选 `--mode coacd`。早期的分件凸包与 USD 写法可用 `--mode components --usd-mesh convex-hull` 对照。当前默认 USD 直接保留导出碰撞体的三角面。前一步凸包已经填掉的空洞仍然存在。
- **只有画面** 的场景可明确选择 `--mode single-floor`，按 `--xy-bounds xmin ymin xmax ymax` 限定重建区域。它只生成一层代理。程序化场景可在确认工程可信后加 `--frames N`，允许原生逻辑实际运行。
- **使用 CSG 搭建的关卡** 可加 `--bake-csg`。普通静态采集只把原生布尔运算组件放入临时场景树，门洞减去的部分不会被当作实体。依赖外部路径的拉伸等不支持项会报告。与 `--frames` 一起使用时捕获已运行的场景。
- **保留 USD 原始碰撞面** 可加 `--usd-mesh source`。完整选中的凹面形状按 Godot 碰撞方向生成三角面，双面碰撞显式加入反向面。旧快照缺失方向信息、选区只保留部分形状时，保留已选代理并报告原因。MuJoCo 仍使用凸体。两端形状数量可以不同。
- **开放面正面位置** 可用 `--mode surface --align-front` 对齐。对已知的单面开放网格，4 mm 代理从正面向后延伸，背面仍会阻挡机器人。不同高程的水平区和大块起伏区域在 USD 中分组写出，顶点位置保持不变。
- **显式固定可动物体** 时用 `--freeze-bodies animatable` 保留升降台一类的 AnimatableBody3D，`rigid` 保留 RigidBody3D，`both` 同时保留两类。只取捕获时刻的形状与姿态。它们不会运动、倒下或被推动。角色、禁用形状和 Area3D 触发区继续排除在实体之外。

| 查看位置 | 含义 |
|---|---|
| `run.json` | `export_status` 和 `route_status` 分开记录。前者为 `verified` 表示两个文件已成功重载并核对导出记录。总状态为 `review` 时需查看 `notes`。 |
| `source/` | 工程快照。可用 `--snapshot converted/source` 重新导出，避免再次启动 Godot。 |
| `model/scene.xml`、`scene.usdc` | MuJoCo 与 OpenUSD Physics 静态碰撞场景。 |
| `model/shapes.json`、`report.json`、`audit.json` | 形状记录、层与跳过原因、近似、可能封闭通道的 `mesh_warnings`、未转换的 `issues` 和落盘核验。 |
| `model/areas.json` | 全快照的区域、形状索引、节点分组和可见信号连接。包含选区之外的区域。 |
| `model/with_visuals.xml`、`with_visuals.usda` | 开启视觉导出后生成。请保留相邻资源和子层。 |
| `model/usd_meshes.json` | 选择原始面时，记录各源形状的三角面、朝向、被替换的 MJCF 代理编号和 USD 分组。 |
| `model/appearance_audit.json` | 重载带材质的模型，核对碰撞、面数、绑定和资源校验值。 |
| `proposal/`、`reference/` | 可选的候选路线、出生点报告和原生射线输入输出。 |
| `model/route_check.json`、`samples.npz` | 选定路线的逐项结果和原始样本。展示与支撑分开记录。 |

启用 `--visuals` 时，转换器按实例解析覆盖材质，并读取支持的外部贴图和内嵌 ImageTexture。查看 `model/appearance.json` 中的 `embedded_albedos`、`missing_textures` 和 `shader_fallbacks`。

### Go2 静态关卡预设

从已有工程开始时，建议先导出一次，检查碰撞体和区域清单。需要试走时再加路线参数。下例使用同一份已导入的工程，各自写入新目录。

```bash
python -m grec --project "$project" --scene res://level.tscn \
  --preset go2 --out results/static
python -m grec --project "$project" --scene res://level.tscn \
  --preset go2 --static-visuals --suggest-route --out results/go2
```

`--preset go2` 仅用于 `--project`，默认采用 `--mode surface --align-front --support-depth-mm local --usd-mesh auto --bake-csg --invisible-walls ignore`。除显式推断碰撞的情况，要求路线时默认回到 Godot 按同一空气墙设置检查源碰撞。裁剪区域 `--roi` 默认关闭自动加厚。最终参数在 `run.json` 的 `options` 中。预设不会开启奖励、冻结移动物体、修改足底或运行控制器。移除 `--suggest-route` 仍然能得到模型。

- `--support-depth-mm auto` 按整块处理。对于正面明确且近似水平的单面支撑，只有没发现可能的下层时才向下增至 20 毫米。下方可能有通道时保留 4 毫米。缺少碰撞覆盖信息时保守回退。
- `local` 会额外尝试分区，保护下层重叠范围，并让内部接缝的下缘向两侧展开。在 `--usd-mesh auto` 或 `source` 下，部分相邻的实体网格盒状代理也可在内部做类似处理。原生盒体、不同层或不同摩擦材质不会据此拼接。检查 `report.json` 中的 `auto_support` 和可选的 `box_seams`，以及 `route_check.json` 的 `thin_supports`。
- `--usd-mesh auto` 允许 USD 保留已核验的多盒实体分解，对其他适合的网格保留碰撞三角形，并对大跨度网格分组。仍需检查实际接触。
- 原生 Jolt 明确报告缩放修正时，可以尝试 `--match-jolt-scales`。仅对验证过的单形状静态物体生效。日志继续保留。缺少原生碰撞时，可检查 `mesh_candidates.json`，再用 `--collision-mesh 精确节点路径` 指定可见的独立网格。推断的碰撞使用视觉检查，不能作为原 Godot 碰撞一致性的依据。

## 静态材质与原角色

用下面的命令验证基础色、UV、透明阈值与渐变。需要能运行 Godot Forward+ 的 Vulkan 设备和可用的显示环境。普通导出不需要显卡。

```bash
python -m grec --project tests/fixture --scene res://bake.tscn \
  --bake-materials --bake-size 256 --static-visuals --out results/colors
GREC_GPU_TESTS=1 MUJOCO_GL=egl python -m pytest -q tests/test_baking.py
```

`--bake-materials` 会再次加载可信工程，默认每张纹理长边 1,024 像素。可以用 `--bake-size` 指定 64 到 4,096。保留经验证的静态基础色和透明度，USD 同时连接遮蔽、粗糙度、金属度以及可用的自发光。对明确给出透明阈值的叶片，MuJoCo 视觉层按纹理轮廓裁切三角面。轮廓简化阈值为 0.75 像素，视觉面数可能增加，碰撞几何保持原状。

`--static-visuals` 隐藏活动主体的美术模型，例如原玩家。显式固定的物体仍保留画面。原始快照与区域信息保留。以上两个选项均自动启用视觉输出。检查 `appearance.json` 的 `bake`、`omitted_visuals`、`mjcf_triangles` 与 `mjcf_cutout_fallbacks`。依赖相机深度、屏幕、时间变化等效果可能降级，世界坐标依赖可能有偏差。不会复制实时着色器、动画逻辑或原有灯光。

## 需要机器人试走时再检查路线

下列命令使用随包标尺。每次都给新的输出路径。

```bash
python -m grec --project tests/fixture --scene res://support.tscn --out results/pad
python -m grec --snapshot results/pad/source --route -3 0 2 0 6 --out results/line
python -m grec --snapshot results/pad/source --suggest-route --out results/auto
python -m grec --project tests/fixture --scene res://native.tscn \
  --spawn-route Pilot --route-source godot --out results/from-player
```

`--route` 的五个数依次是起点 X、Y、地面 Z、航向角（度）和长度（米）。平直路线检查宽 0.60 m，地面高度容差 30 mm。建议路线会尝试向上的近水平面，可用 `--xy-bounds` 限制自动搜索。全图最长空地可能与游戏任务无关。若希望路线经过玩家出生点，使用 `--spawn-route`。存在多个 CharacterBody3D 时需要给出精确节点路径，例如 `--spawn-route Player`。角色可能在路线中段。

默认用视觉和 MJCF 核对支撑。首次射线碰到纯触发区下的显示物时，会保留命中并继续查下方几何。区域还带实体、形状禁用或信息不足时，保守保留原命中。金币上方的射线不能凭空补出下方的地面。

草叶等视觉物件遮住地面时，可在可信原工程上明确加 `--route-source godot`。它会重新加载关卡，向下检查实体支撑，向上和沿通道检查净空，逐点对照 MJCF。视觉偏差仍写入报告。原生查询失败时不发放通过的路线。普通导出不调用这个步骤。

全图栅格过大时，`--suggest-route` 会先在角色和碰撞体附近尝试最多四个局部区域，范围记在 `proposal/report.json`。显式给出的 `--xy-bounds` 仍生效。只有选择 Godot 原生检查时，才会在视觉提议不可用后尝试从实体顶部提出候选。候选必须通过原地图和导出模型的实际检查。通过平地检查只表示该段可供试走，仍需确认能否从出生点抵达。

`route_status` 可为未请求 `not_requested`、未运行 `not_run`、可试走 `eligible`、被拒绝 `rejected` 或无法提出候选 `unavailable`。只有主命令核验通过才生成 `model/route.json`。模型或路线被改动后需重新核验。触发区元数据随 `python -m grec.merge converted/model merged` 保留，旧路线不会自动沿用。

例如，原场景文件为 `main.tscn`、角色路径是 `Player`、碰撞地形是大型开放网格时，可做如下对照。确认上层加厚不会挡住下方通道后再使用 20 mm 参数。

```bash
python -m grec --project "$project" --scene res://main.tscn --out results/islands \
  --mode surface --support-depth-mm 20 --visuals \
  --route-source godot --spawn-route Player
```

## 不带机器人也能检查接触

```bash
python -m research.drop_probe results/pad/model --at 0 0 4 --expected-z 2 --out results/drop
python -m research.ray_check results/pad/model --project tests/fixture \
  --bounds -5 -2 -1 5 2 3.6 --count 2048 --out results/rays
```

落球工具只在内存里加一个 1 kg、默认半径 0.1 m 的球，运行 2 秒。参考面高度只用于事后评分。除末态球底还要看横移和最后 0.2 秒抖动。要在 Isaac Sim 里测落球，使用已配置的 Isaac Sim 5.1 Python 环境运行同一模块，添加 `--backend isaac` 并更换输出目录。射线对照仍用转换器 Python，加 `--isaac-python "$ISAAC_PYTHON"` 可同时比较三个引擎。射线从实体内部发出时可能出现引擎差异，`start_breakdown` 单列可能的起点重叠，主结果仍包含全部查询。

## 可选区域事件

普通导出不自动生成脚本、拾取动作或奖励。指定训练目标时，`grec.events.PointTask` 支持监测状态明确、掩码匹配的球、盒、圆柱和胶囊。每轮调用 `reset()`，每步 `step(xyz)` 输入世界坐标点。默认得分为零。初始已在区域内记作 `initial_inside`，不会获得进入奖励。重复进入只在第一次从区外进入时给设定的分数。以下命令需要已经准备好的 Go2 模型和 v5 策略。

```bash
python -m research.walk results/line/model --out results/walk-pad
python -m grec.events results/line/model --area Beacon --trace results/walk-pad/trial_00.csv \
  --first-entry-reward 1 --out results/marker.json
```

点检测可以用于任务标记。它不还原任意 GDScript 或整台机器人的接触，也不能保证发现采样间的短暂穿越。金币吸引范围与真正拾取是两个事件。遇到不支持的活动形状，程序会明确拒绝代算。

### 指定进入、回避和奖励

从 `model/areas.json` 找到准确的节点路径。以下命令对应 Village Dawn，其他关卡需要用实际路径替换。无论有无目标，触发区都不会自动变成障碍物。导出后先查看 `route_check.json`，检查任务条件、起点和支撑。下文的试走和回放需要先完成 Go2 与策略准备。

```bash
python -m grec --project "$project" --scene res://Scenes/village_dawn.tscn \
  --preset go2 --static-visuals --suggest-route \
  --target-area Coin00 --avoid-area MovingSpikes --robot-layer 1 \
  --out results/task

model=results/task/model
python -m research.walk "$model" --out results/task-mj --visuals
scripts/walk_isaac.sh "$model" results/task-px --visuals
python -m grec.tasks "$model" results/task-mj --out results/base.json

python -m research.area_check "$model" results/task-mj --project "$project" \
  --area Coin00 --area MovingSpikes --out results/native
python -m grec.tasks "$model" results/task-mj --body-report results/native \
  --first-entry-reward 1 --out results/body.json
```

- 目标区按路径指定一个，回避区可以重复指定。机器人层使用位掩码，与区域的监测掩码相交才启用。常规评分按 50 Hz 机身中心。第一次从外部进入才有资格得分，默认分值为 0。起步已在区内时，本次任务不通过，离开再进入也不得分。到达、触发、回避和得分分别记录。奖励不反馈给行走策略。
- Go2 预设用半径 47 厘米的初态包围球检查目标区，覆盖起点左右各 12 厘米的扰动。新策略的复位姿态需要至少 46.198 厘米才能覆盖全部碰撞形状的包围球。旧版 Go2 目标路线在启动试走时也会重新检查。优先横向或纵向，必要时再尝试对角线。行进中使用距支撑面 32 厘米的名义中心找目标，回避采用保守边界。最终应检查真实轨迹。
- `research.area_check` 从已验证的静态导出目录读取 `run.json` 和 `source/`，在可信的原 Godot 工程中复制选定的区域形状，在独立物理空间逐帧查询机身中心和 Go2 的 23 个碰撞形状。仅适用于第 0 帧快照。空心三角面允许重叠检测，不为其猜测内部。这个过程不会移植吸引、计分或移动机关的脚本。
- 要在回放时隐藏纯触发区的独立网格，给 `research.render_walk` 或 `research.usd_replay` 添加 `--collect-target`。可叠加 `--body-report results/native` 使用整机首次重叠。对 Isaac Sim 的记录要单独生成对应的原生查询目录。换用其他模型、轨迹或掩码会被拒绝。
- 两端都可加 `--first-seed 1742 --trials 1` 复核单次初态。`summary.json` 中 `contact_screen` 区分到达与需要复查的受力。MuJoCo 逐步记录朝下接触、同一只脚上的相向大力和单点超过十倍体重的情况。Isaac Sim 没有同口径的逐步数据，这些字段显示未测。MuJoCo 的 `--foot-contact firm` 会改变足底接触和峰值力，做默认对比时不要添加。

### 只有导出包时怎样按整机计分

如果已准备好同一版本的 Go2 模型，可以只用导出的环境和试走文件。对于盒体、球、胶囊和圆柱触发区，下面的命令在独立查询模型中离线核对机器人碰撞形状。它接受 MuJoCo 或 Isaac Sim 的轨迹，不需要启动 Godot，也不会修改产生轨迹的世界。网格触发区仍需原生查询。

```bash
python -m research.area_check "$model" results/task-px --standalone \
  --area Coin00 --area MovingSpikes --out results/portable
python -m grec.tasks "$model" results/task-px --body-report results/portable \
  --first-entry-reward 1 --out results/portable-score.json
```

`--standalone` 使用导出区域的解析参数，`--project` 在原工程里核对区域形状。用其中一种生成报告即可。两种报告均可供计分和拾取画面使用。

## 让 Go2 穿过导出的门洞

在仓库根目录运行以下命令。先核对[模型和策略的来源与使用条款](README.md#model-sources)。第一条获取命令只取机器人模型。第二条取固定版本的第三方 ONNX 权重，核验校验和后再用 128 组输入比对推理结果。已有相同版本时可以跳过。模型与权重保存在本地，不随本仓库分发。

```bash
source scripts/env.sh
bash scripts/get_deck_inputs.sh --robot-only
python -m research.prepare_policy --download-symmetry
python -m research.walk example/model --out results/door-mujoco
python -m research.gait_check example/model results/door-mujoco --out results/door-mujoco-gait.json
```

可选的 Isaac Sim 测试需另备已配置好的 Isaac Sim 5.1 Python 环境。先留在转换器环境生成关节数据，再让脚本调用指定解释器。两端走同一条 3.8 米直线，采用同一份第三方 Go2 强化学习策略 `symmetry_v1_77k`。控制器由仿真真值纠偏，未启用自主视觉导航。

```bash
python -m research.robot_spec
export ISAAC_PYTHON=/absolute/path/to/isaac-environment/bin/python
scripts/walk_isaac.sh example/model results/door-isaac
```

[默认策略由 wty-yy 提供](https://huggingface.co/wty-yy/go2_rl_gym_data/tree/main/go2_rl_robotlab)。在本地已有这一版本的 `policy.onnx` 时，可以运行 `python -m research.prepare_policy --symmetry /path/to/policy.onnx`。两端由同一份控制器读取过去 10 帧的观测和命令。每轮重置都会清空历史，缺少指定的权重会报错。用 `--speed 0.65` 可调整前进速度指令。

试走报告把到达与步态单独记录。巡航时，`research.gait_check` 复核每只脚从低于 5 毫米到高于 10 毫米的次数，并统计足部受力、机身起伏和估计滑移。该命令限平地路线。旧版 EPPL v5 有同步跳跃现象。复现旧实验时才需要去掉获取脚本中的 `--robot-only`，单独执行 `python -m research.prepare_policy` 并指定 `--policy eppl-v5` 或 `--policy eppl-v6`。

## 从已有室外地图到双端试走与回放

对于有开放碰撞面的关卡，可以这样尝试。先完成上面的机器人与策略准备，指定已导入的可信工程 `project`，核对场景路径并按实际净空决定下衬厚度。

```bash
python -m grec --project "$project" --scene res://main.tscn --out results/outdoor \
  --mode surface --align-front --support-depth-mm 20 --usd-mesh source \
  --static-visuals --bake-materials --suggest-route --route-source godot
```

先检查 `run.json`、`model/report.json` 和 `model/route_check.json`。路线通过后可执行下列命令。试走的 `--visuals` 会核验带材质版本，去掉时使用纯碰撞模型。每次使用新的输出目录或文件。

```bash
model=results/outdoor/model
python -m research.walk "$model" --visuals --out results/mj
scripts/walk_isaac.sh "$model" results/physx --visuals
MUJOCO_GL=egl python -m research.render_walk "$model" results/mj/trial_00.csv \
  --out results/walk.mp4 --width 1920 --fps 50 --azimuth 135 --orbit 70 \
  --elevation -22 --distance 1.68 --end-distance 1.38 --lead .06 --lift .05 --fovy 50
python -m research.usd_replay "$model" results/physx/trial_00.csv --out results/replay
"$ISAAC_PYTHON" -m research.render_usd results/replay/replay.usda \
  --out results/rtx.png --at 2 --width 1600
"$ISAAC_PYTHON" -m research.render_usd results/replay/replay.usda \
  --out results/rtx.mp4 --width 1920 --fps 50 --subframes 4
```

长片渲染前可用下列命令检查相机。参数要和渲染时相同。脚部、躯干和各连杆的代表点每 20 毫秒取样，报告会列出出画或遭遮挡的时间段，以及挡住机器人的美术网格。加上 `--require-clear` 会在发现问题时返回非零退出码。若拍摄时启用 `--collect-target` 或 `--body-report`，检查时也应传入相同选项。

```bash
python -m research.camera_check "$model" results/mj/trial_00.csv \
  --out results/camera.json --azimuth 135 --orbit 70 --elevation -22 \
  --distance 1.68 --end-distance 1.38 --lead .06 --lift .05 --fovy 50
```

检查使用 16:9 取景框和 MJCF 显示三角面。透明贴图按实心面处理，自遮挡和 USD 美术差异仍需查看成片。

两个渲染命令都能输出单帧 PNG 或连续 MP4。视频需要包含 libx264 的 FFmpeg。使用 `--fps 50` 可保留每个控制周期的姿态。相机平滑跟拍，机器人直接使用记录的机身位姿和 12 个关节角。两端的 CSV 都可交给 MuJoCo 渲染以便固定视效对比。原生 RTX 渲染另需兼容的显卡，首次启动可能编译数分钟。

在 Isaac Sim 中打开 `replay.usda`，选择 `/World/Walk/Camera`，按每秒 50 个时间码播放。保留相邻的 `motion.usdc` 和模型目录。回放层展示采样动作，并加入天空光、日光和跟随相机的补光。需要实时仿真时加载模型目录下的碰撞文件或带材质文件，并加入可控制的机器人。再分发场景前请核对机器人和原地图的素材条款。

[门洞结果](evidence/door-symmetry.csv)中，新策略在 MuJoCo 3.9.0 和 Isaac Sim 5.1 CPU PhysX 均为 10/10 到达，仿真时间中位数分别为 6.69 秒与 6.14 秒。另存[历史 EPPL v5 对照](evidence/doorway.csv)。

## 复现地板分块对照

本历史试验需要 EPPL 的 v5 和 v6。先运行 `bash scripts/get_deck_inputs.sh` 和不带参数的 `python -m research.prepare_policy`。该试验只需 MuJoCo 环境。测试两份平地策略、四种分块和每组十个初始扰动。代码检查结果是否与仓库中[逐次记录](evidence/trials.csv)一致。不同平台的浮点差异可能导致轨迹不同。

```bash
python -m research.deck_benchmark --out results/my-deck
python -m research.compare_deck evidence/trials.csv results/my-deck
```

![两份 Go2 策略在相同地板不同碰撞分块下的到达时间](evidence/trials.png)

在 1,536 块地板上，v5 在原时限内 1/10 到达，9 次超时，0 次跌倒。延长到 60 秒后有 9/10 到达。v6 在原时限内已经有 10/10 到达。v6 和延时均为看过原结果后追加的对照。上游部署脚本特别提醒 v5 的跳跃式步态。详见[实验说明](README.md#how-collision-partitions-affect-walking)。

作者为 Ruochen Hou。引用请使用 [CITATION.cff](CITATION.cff)。本版本尚未指定软件许可证。
