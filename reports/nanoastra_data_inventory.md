# nanoAstra 来源数据与本项目准备清单

核对日期：2026-11-30。此清单整理官方来源页和论文用量，供手工选择、下载；本次未执行数据下载。公开体量为发布方页面口径，未逐文件核验字节数，也不表示本地已下载完成。

## 数据入口

nanoAstra 的训练来源与筛选后用量见[论文 §2.1](https://arxiv.org/html/2611.29338v1#S2.SS1)。下面的“论文用量”是其处理后的训练部分，不能据此推算原库下载大小；FineART 是我们选择的首轮主数据，并非论文列出的训练来源。

| 数据 | 类型 | 官方数据入口 / 仓库 ID | nanoAstra 论文用量 | 本项目用途 |
| --- | --- | --- | --- | --- |
| **FineART** | 真机双臂遥操作，四视角、动作和子任务标注 | [lerobot/FineART](https://huggingface.co/datasets/lerobot/FineART) · [文件目录](https://huggingface.co/datasets/lerobot/FineART/tree/main) | 未列入其训练来源 | 当前 FAST 数据主线；已有下载任务，完成范围以本地审计为准 |
| **Honey-Data-V2** | 通用视觉语言指令数据 | [HoneyDataV2/Honey-Data-V2](https://huggingface.co/datasets/HoneyDataV2/Honey-Data-V2) · [文件目录](https://huggingface.co/datasets/HoneyDataV2/Honey-Data-V2/tree/main) | 约 **155 万条**视觉语言样本 | 可提前准备，用于通用视觉语言能力保持的混合 SFT 对照 |
| **ABC-130K** | 真机双臂遥操作 | [XDOF/ABC-130k](https://huggingface.co/datasets/XDOF/ABC-130k) · [文件目录](https://huggingface.co/datasets/XDOF/ABC-130k/tree/main) | **1,203.4 h** | 后续扩大真机任务覆盖，或复现其数据处理方法 |
| **AgiBot / AgiBot World** | 真机操作数据 | [agibot-world/AgiBotWorld-Beta](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Beta) · [Alpha 子集](https://huggingface.co/datasets/agibot-world/AgiBotWorld-Alpha) | **990.0 h**；具体 release / episode 清单未确认 | 跨场景、本体扩展；这两个链接是官方发布入口，不代表已确认 nanoAstra 的精确下载版本 |
| **HiFi-UMI** | 手持双臂采集设备记录的真实操作 | [simple-world-lab/HiFi-UMI-2K](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K) · [文件目录](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K/tree/main) | **1,784.6 h** | 后续补充 EEF 轨迹、场景与操作覆盖 |
| **HY-UMI / Hy-UMI-10K** | 手持 UMI 真实操作 | [tencent/Hy-Embodied-0.5-VLA-Data](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data) · [文件目录](https://huggingface.co/datasets/tencent/Hy-Embodied-0.5-VLA-Data/tree/main) | **1,332.5 h** | 后续补充 UMI 操作覆盖；数据仓库名称与论文简称不同 |

四项机器人数据在 nanoAstra 处理后合计 **5,310.5 h**。其通用视觉语言部分约占可训练 token 的 **37.3%**，这是 token 比例，不是样本数比例，也不是我们已确定的训练配比。[来源：nanoAstra 数据配方](https://arxiv.org/html/2611.29338v1#S2.SS1)

## Honey-Data-V2：先准备什么

公开全集约 **5.81 TB**，含 **420 个子集**、约 **1,971 万个 image groups / 4,430 万条 conversations**。一个 image group 可含多条对话，行数不能直接当作 SFT 样本数。目录按任务分组，图像与对话存储在 Parquet 中。[官方数据说明](https://huggingface.co/datasets/HoneyDataV2/Honey-Data-V2)

| 官方目录 | 页面公布体量（约） | 内容 |
| --- | --- | --- |
| `General/` | 1.75 TB | 通用视觉问答 |
| `Grounding/` | 0.75 TB | 视觉定位 |
| `OCR/` | 0.37 TB | 文字识别 |
| `Document/` | 0.67 TB | 文档理解 |
| `Chart/` | 0.87 TB | 图表理解 |
| `STEM/` | 0.07 TB | 科学、技术与数学任务 |
| `Caption/` | 1.21 TB | 图像描述 |
| `GUI-Grounding/` | 0.12 TB | 界面定位 |

以上为舍入后的目录量，不能相加作为精确下载预算。[官方组成表](https://huggingface.co/datasets/HoneyDataV2/Honey-Data-V2#composition)

**准备建议（本项目建议，非 nanoAstra 的精确抽样清单）：** 可以先按子集准备通用问答、定位及少量其他类别，建立覆盖多种能力的回放池；下载准备与是否进入第一轮训练分开。nanoAstra 只抽取其中约 155 万条，本次查阅的论文与官方 README 没有给出可直接复现该抽样的完整样本 ID / 各子集配额，因此不把全集下载等同于复现其配方。

数据包含 `cot_level=short/long` 和标注来源 `provenance`。首轮 FAST 混合时需检查实际答案、思考标签与模型模板；`short` 不自动等于无思考输出。建议按 image group 分组划分，避免同图不同问答跨训练/验证集。这里的通用长推理数据也不等同于机器人反事实或纠错数据。[字段说明](https://huggingface.co/datasets/HoneyDataV2/Honey-Data-V2#record-fields)

## 机器人来源的发布范围

| 来源 | 官方公开口径 / 格式 | 下载选择时的区别 |
| --- | --- | --- |
| [ABC-130K](https://huggingface.co/datasets/XDOF/ABC-130k) | 数据卡列 130,703 episodes、3,590.7 h；MCAP，子任务标注为独立文件 | 原始发布入口为 XDOF；其他账号的 LeRobot 转换版需另记转换版本与覆盖范围 |
| [AgiBot World](https://github.com/OpenDriveLab/AgiBot-World) | README 列 Beta 1,003,672 trajectories，Alpha 为其筛选子集 | Alpha/Beta 不作为两份独立数据累加；HF 页面需要登录并获得访问权限；nanoAstra 的具体版本仍待确认 |
| [HiFi-UMI-2K](https://huggingface.co/datasets/simple-world-lab/HiFi-UMI-2K) | 公开 **2,000 h**，来自 **20,000+ h** 采集库；六视角，LeRobot v3-style Parquet + MP4 | 公开部分不等于完整采集库；数据是 robot-free 手持采集，不能记作真机遥操作 |
| [HY-UMI 官方项目](https://github.com/Tencent-Hunyuan/Hy-Embodied-0.5-VLA#-data) | 完整采集库 **10,000+ h**，公开 **2,000+ h**；22 个 Lance 表，采用 LeRobot v3.0 schema | 读取时按 Lance 格式处理，不能直接套用 FineART 的 Parquet + MP4 读取器；`10K` 不表示公开仓库有 10K 小时 |

## 本地目录约定

建议继续使用 `dataset/wm_share/data/<发布方>/<仓库名>`；以下只是路径约定，不表示目录已经创建或数据已下载：

```text
dataset/wm_share/data/
├── lerobot/FineART/
├── HoneyDataV2/Honey-Data-V2/
├── XDOF/ABC-130k/
├── agibot-world/AgiBotWorld-Beta/       # 或按实际选择使用 Alpha
├── simple-world-lab/HiFi-UMI-2K/
└── tencent/Hy-Embodied-0.5-VLA-Data/
```

每次选定下载范围时记录 repo ID、revision/commit、子集或文件范围、实际字节和完成状态。现有 FineART 下载由用户继续处理，其他来源也由用户自行选择和下载；本清单不启动或改动任何下载任务。

首轮仍以 **FineART FAST 数据**为主，Honey 可并行准备作能力保持对照，四项 nanoAstra 机器人来源作为后续扩展。完整方案见[数据合成与训练顺序](language_native_world_model_plan.md#9-建议的执行优先级)。
