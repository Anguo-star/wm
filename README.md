# WorldModel 技术调研与数据规划

## 新增研究主线｜Language-Native Embodied World Model（2026-11-30）

![原始生成风格的语言原生世界模型方案主图](reports/assets/language_native_world_model_generated.webp)

- **[论文式主图（原始美术版 / 可编辑 HTML 版切换）](reports/language_native_world_model_blueprint.html)** · [在线预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wm/blob/main/reports/language_native_world_model_blueprint.html)
- **[研究方案与待定问题（Markdown）](reports/language_native_world_model_plan.md)**：FineART 数据、语义动作 / Future SFT、同起点反事实、快慢 Thinking、真实反馈纠错、AReaL verified RL、实验矩阵与失败判据。
- **[nanoAstra 来源数据与下载准备清单](reports/nanoastra_data_inventory.md)**：Honey-Data-V2、ABC-130K、AgiBot、HiFi-UMI、HY-UMI 官方链接，区分原始公开范围与论文实际用量；下载由用户自行处理。
- **[原有 nanoAstra × FineART 路线图（已增补）](reports/nanoastra_fineart_semantic_world_model_roadmap.html)**：新增 H800 仿真适配、真机 action 准确度、跨本体重定向、真实/仿真数据比例与自建场景决策门。

**硬件口径修正：H800，而非 A800。** 优先在 H800 节点用 CPU/OSMesa 跑 MuJoCo（LIBERO / RoboCasa）小规模评测；RoboTwin 的 SAPIEN Vulkan 在 H/A 系 GPU 上可能不稳定，Isaac Sim 5.1 官方不支持没有 RT Cores 的计算卡。需要大规模视觉仿真时采用 RTX 仿真 worker，H800 负责模型训练与推理。以上为方案判断，**尚未在本机跑过兼容性测试**。

**训练数据口径：** FineART 为真机遥操作记录，RoboTwin 公共动作轨迹为仿真数据。先核查 target action vs measured joint、时间延迟、FK/IK、TCP 和机器人坐标系；不要按相同 14D 直接跨平台执行。后续以真实数据锚定操作精度，以仿真补足反事实、失败与纠错，再通过 closed-loop success 判断收益。

**当前执行建议：** 首轮先用 FineART 合成快思考数据，不以集齐 nanoAstra 原始数据为前置；建议从 Qwen3.5-9B 的 FAST SFT 开始，CPT 保留为对照，模型规模可配置。快慢共用 episode / 时间 / 动作段索引并保留未来证据；先审核 FAST 样例，再在同一批轨迹上试制少量慢思考样例，确认格式后决定是否联合扩量，不同时启动两套全量标签生产。详见[数据合成与训练顺序](reports/language_native_world_model_plan.md#9-建议的执行优先级)。

---

## 本地训练环境

- [持久化 uv 环境、源码 Swift 启动与 FineART 数据处理计划](environments/swift/README.md)：支持当前 FAST SFT 路线，环境放在 `dataset/ag_data/wm_runtime/`。
- 首次构建：`bash scripts/setup_swift_env.sh`；新容器挂载后：`source scripts/wm_env.sh`。
- 环境检查：`python scripts/check_swift_env.py --gpu`；训练入口：`bash scripts/train_fineart.sh`（需设置模型与转换后的 train/val JSONL 路径）。
- [WM 云侧入口与旧任务共存](environments/swift/CLOUD_STARTUP.md)：旧 `algorithm/ag_algo/startup.sh` 保持原样；WM 使用独立 `startup_wm.sh`，或仅在 WM 任务中将 `run_shell_script` 设置为 `scripts/startup_from_legacy.sh`。
- 下面的数据容量描述是历史核验记录；本地下载完成量以实际文件与 episode 审计为准。

## 专项实验路线图

- [nanoAstra × FineART：Language-First Embodied Learning 实验路线图](reports/nanoastra_fineart_semantic_world_model_roadmap.html)：阶段一比较 LeRobot/FineART 的数据处理与 SFT，阶段二验证语言未来状态预测和闭环动作选择；[网页预览](https://htmlpreview.github.io/?https://github.com/Anguo-star/wm/blob/main/reports/nanoastra_fineart_semantic_world_model_roadmap.html)。

`index.html` 是独立可打开的中文报告，保留技术调研、通用世界模型设计、34 项数据目录、16 组训练配方及专项探索。

2026-11-26 新版 Predictor 方案已写入 HTML：目录收录按监督适配、采用证据和可用性判断，区分默认训练、增量、专项与评测。新增 Gen-HumanEgo、EgoMimic、HoloAssist、HD-EPIC、Open-HumanWAM-50K，并保存 10 组采用证据与选型决定。

- 默认 S1：Gen-HumanEgo 35%、EgoDex 15%、DROID 20%、Bridge 10%、EPIC 5%、SSv2 5%、LIBERO 5%、RoboCasa 5%。按有效单视角时序窗口采样。
- S2：真实机器人 60%、人类交互 20%、受控仿真 15%、操作语义 5%；历史分支生成后单独替换配额。
- 通用视频、图文/编辑和导航默认不占首轮主训练配额，分别做增量或专项。HD-EPIC 保留独立评测。
- `tools/data/predictor_plan.json` 是待验证训练配置；`reports/predictor-data-review.json` 记录采用证据。**本轮未执行训练。**
- Gen-HumanEgo 的完整远端范围为 **62,035,012,405,416 bytes / 44,636 文件**。用户表示已下载，但未提供本地目录，本轮没有将远端容量冒充本地容量。
- Open-HumanWAM 全库查询触发 429，改为完成全部分规模索引的核验：**1,538,777,125 bytes / 10 文件**。发布仍在上传，这不是 50K 小时视频的精确容量。
- 下方“首批”是既有容量选择口径，与新版默认训练来源和采样概率分开。

截至 2026-11-26 已完成本轮可访问范围的容量核验，**未读取或保存训练文件正文**。本轮查询文件树、发布清单、DOI 登记和 HTTP 响应头。

| 核验结果 | 项目与范围 |
| --- | --- |
| 27 项逐文件容量 | 16 项已选文件 + 11 项完整指定范围；每项保留范围、版本、逐文件字节和证据 |
| 首批精确选择 | **13 项、2,631 个文件、1,653,563,899,540 bytes（1.653564 TB）** |
| 扩展精确选择 | Human-1M 完整批次、Kinetics-700 train、OXE 三个 train 子集；另计 903,193,743,103 bytes |
| SCAND | 官方 DataCite 登记 v5.2 的 284 个容量值合计 **344,324,920,157 bytes**；没有路径映射，不充当下载清单 |
| Panda-70M | 官方 2M 索引 ZIP **114,255,340 bytes**；索引与源视频容量分开 |
| HowTo100M | 已核对作者公布的预处理视频约 **12 TB**（原文 12Tb）；账号申请入口有效，旧公开索引链接 404，精确清单需授权 |
| 无法读取官方精确清单 | **Ego4D、Ego-Exo4D**：官方清单返回 403，需已获授权的 AWS 凭据 |
| 尚未生成 | 自建仿真没有现成文件，生成后统计；不当作已核验的零字节 |

EPIC 已按原规划 100 GB 配额选择 67 个完整 train 视频及标注，全部 68 个文件的 HEAD 长度与发布清单一致。SSv2 的 HEAD 返回 403，但流式 GET 响应头可读：只取 Content-Range 总长后关闭响应，不读取正文，三个发布文件共 19,450,115,851 bytes。

Human-1M 只核验一个完整 `data/meta/videos` 批次，不能称为整个 100K 小时数据的容量；Molmo2-Cap 只覆盖该标注仓库。RxR 完整 train pose traces、配套标注和 Matterport3D Habitat 场景包共 31,882,527,315 bytes / 158,937 文件，作为扩展范围单列。场景包的训练划分和内容使用许可仍须遵守发布方要求。

| 路径 | 用途 |
| --- | --- |
| `tools/data/` | 数据来源、子集配置和元数据核验器 |
| `tools/data/datasets.lock.json` | 固定 HF commit、EPIC 标注版本、明确的发布范围与子集规则 |
| `reports/data-capacity/capacity_report.json` | 内置于 HTML 的汇总报告，可再次导入 |
| `reports/data-capacity/manifest.json`、`files.csv` | 已选文件清单与精确容量 |
| `reports/data-capacity/inventories/` | 完整指定范围文件树；压缩文件只含元数据 |
| `reports/data-capacity/evidence/` | 响应头、DOI 登记容量、来源核对与访问结果 |
| `scripts/update_capacity_assets.py` | 从本地报告重建 HTML 容量区域和内嵌工具包 |

```bash
python -m pip install -r tools/data/requirements.txt
# 只查询元数据；全部扩展范围的文件树较大
python tools/data/wm_data.py plan --config tools/data/datasets.lock.json --all-datasets --out wm_plan
# 返回码 2 表示有条目不能直接组成下载清单；不把已核验的扩展范围视为失败

# 从本地快照同步 HTML，不访问网络
python scripts/update_predictor_plan.py
python scripts/update_capacity_assets.py
python -m pytest -q tests/
```

页面支持离线查看结果、下载完整工具包和报告、导入报告、恢复内置结果及导出目录 CSV。真实数据下载必须另外确认许可并显式使用 `download --execute`。本次未执行真实数据下载、解压或训练样本检查，也未配置 GitHub Pages。
