# Language-Native Embodied World Model｜研究方案与待验证问题

> 2026-11-30 · **研究计划，不是已完成实验结果**。主图：[原始美术版 + 可编辑 HTML](language_native_world_model_blueprint.html)；已有详细路线：[nanoAstra × FineART](nanoastra_fineart_semantic_world_model_roadmap.html)。本方案只增加可验证未来预测、快慢决策、数据-控制-评测接口和 H800 资源决策，不覆盖历史方案。

## 1. 核心问题与架构边界

**目标：**基于一个原生多模态 VLM（建议 Qwen3.5-2B 起步）同时学习：当前进度 → 可执行动作；给定候选动作 → **语言空间的实际未来后果**；候选后果 → 选择；执行后观察 → 偏差纠正。**同一权重**可在 `/no_think` 直接行动和 `/think` 先预测再行动之间切换，后续可使用 AReaL 接入环境 verified RL。

- 慢模式是**在一次回复中以初始真实观测为依据的语言假想**，没有获取新图像；不能把自生成的 future 当作真实观测循环投喂。下一轮只有真实执行/仿真执行后才读到 `o_{t+1}`。
- 预测目标优先选择**与决策相关且可核验**的事件/关系（物体移动、接触、相对方向、稳定性、子任务成败）；不是让模型写漂亮的自然语言。连续微小位姿、插孔/软体等精密接触仍可能需要视觉/状态分支，不预先宣称语言可取代一切视觉 WAM。
- 避免仅由长 CoT 提升 token 预算；设置相同候选动作数量/延迟预算的对照。AReaL 的 RL 只使用环境 verifier/真实物理结果，不把模型自评当奖励。

## 2. 可信数据来源：真机 vs 仿真

| 数据 / 场景 | 数据本质 | 优先用途 | **不能直接推断** |
|---|---|---|---|
| [FineART](https://huggingface.co/datasets/lerobot/FineART) | **真实 ALOHA 式双臂遥操作**；约 1718h、40543 episodes、151 tasks、四路 RGB、14D state/action、30fps；人工子任务与 episode 质量信息 | 语义动作 SFT；真实执行后的局部未来监督；从失败/成功片段学习预测偏差 | 不能假设已有同初态不同动作反事实；不能把数据里的动作数值直接用到 RoboTwin 机器人 |
| [Galaxea Open-World](https://huggingface.co/datasets/OpenGalaxea/Galaxea-Open-World-Dataset) 等真机公开数据 | 其他机器人本体、控制接口与场景分布 | 后续多场景/本体泛化 | 不能直接混合未经标定的 joint/EEF 数值 |
| [RoboTwin 2.0](https://robotwin-platform.github.io/doc/) 公开轨迹 | **仿真数据**；机器人 / 相机 / action 与 FineART 不同 | 目标仿真控制 SFT、同初态 A/B 分支、可验证接触和任务结果；训练失败恢复 | 无 RTX 的 H800 不应被预设能稳定跑其 SAPIEN3 Vulkan 视觉环境 |
| [LIBERO](https://libero-project.github.io/) / [RoboCasa](https://robocasa.ai/) | MuJoCo **仿真环境/示范** | 最先做闭环控制 smoke test、动作接口/奖励/视觉链路；CPU OSMesa 渲染可用 | 即使能在 H800 节点运行，也不意味 FineART 动作可以零转换进入 |
| [RoboUniverse-10K](https://github.com/Einsia/RoboUniverse-10K) | Isaac Sim 5.1 多任务交互与最终 verifier，侧重 coding agent | 后期丰富多步骤和工具操作、可重置反事实实验 | **不是**现成 dense reward/机器人 RL 训练器；RTX 仿真资源需另备 |

**采样策略：** 第一轮选 FineART 中视觉清楚、接触标记易判断、指令明确的 pick / lift / place / release 任务；少量固定 episode 验证数据链再扩规模。不要认为“真实数据永远优于仿真”：真机是接触/外观/传感器事实的锚点，仿真是反事实覆盖和低成本反复干预的核心补充；为提升 **特定真机** 末端精度，最终仍需要同目标机器人本体的真实执行/纠错数据，未必需要自建完整仿真环境。

## 3. 最重要的新 Gate：原始 action 是否真的准确/可执行？

FineART 的 `action` 是记录的**命令/目标值**还是实测下一帧关节角，需要按数据集 schema 和 LeRobot 记录器确认；不同动作空间有绝对/增量、joint/EEF、归一化、左/右臂顺序、夹爪正反等差异。不能仅凭 14D 维数相同就认定 FineART 和 RoboTwin 控制兼容。

**动作链路可复现审计（G0）**

1. **单位 / 语义：** 逐关节核对 `[rad / deg]`、absolute target vs delta command、gripper 0/1 与尺度；时间戳和相机-机器人同步；控制 frequency，动作 chunk 的时长与 reset 定义。
2. **关节到末端：** 核对机器人 URDF、关节顺序、TCP 定义、基座/相机外参、FK/IK；同一条轨迹 `joint → EEF → semantic primitive → EEF → joint` 的循环误差。
3. **命令与实际：** 在有连续状态的轨迹上比较 `a_t` 与 `q_{t+1}` / `q_{t+k}`，估计控制滞后与饱和误差；若目标≠实际，需考虑 observation-to-target 差异。
4. **可执行性：** 对同一执行器跑解析后的 joint action / EEF 指令，记录解析率、关节/末端位姿误差、碰撞率、轨迹可达率、夹爪接触/释放事件、一段轨迹回放后的误差；数值文本应约束格式与分辨率。
5. **跨本体转换：** 若 FineART 和仿真机器人不匹配，不能只投影 14 个数字。需要**关节定义/坐标/EEF 目标重定向**，然后使用 IK / motion planner 生成目标机器人控制。先用目标仿真自身演示保证闭环工作，再用 FineART 迁移模型检验跨平台泛化。

**判定门：** G0 若不能证明语义动作可重放、EEF 误差可接受，就先回退为同平台 joint-relative 文本输出，**不继续扩大训练数据**。离线 `L1/MSE` 只能辅助，不能替代真实任务 success。

## 4. 两类因果监督：已发生的事实与未执行的候选

### D1. Progress + Action（nanoAstra 路线）

```
Input:  current RGB views + proprioception + task + executed history
Target: progress: approaching the blue cup
        action:  left_arm [move x +2.0cm, gripper close]
```

动作标签必须来自可执行状态/控制序列，经事件分段（夹爪、转向、暂停），而非 LLM 自行编造。

### D2. Action-conditioned Future（真实未来监督）

```
Input:  (o_t, robot_state_t, instruction, candidate_action=a_t)
Target: future.object_relation=held_by_gripper
        future.motion=upward; future.contact=stable
        future.subgoal_success=true
```

Target 由真实 `o_{t+H}` + 连续状态 / 人工标注 / 可核验自动标签产生；**学生输入只包含 t 之前的观测，不能见到未来图像或 verifier 字段**。可能存在遮挡或未观测动力学时，允许不确定性。

### D3. Paired Counterfactual（同起点仿真分支）

```
Reset same simulator state S_t
  branch A: close gripper → lift; verify grasp/contact / object raised
  branch B: lift without closing; verify no grasp / object stays
Training: predict future_A, future_B, rank A vs B, output chosen action.
```

先验证 reset/restore 后状态与随机源一致，**保证不同分支唯一主要差异为指定 action**。不要全用明显好/坏动作；加入距离阈值近、接触临界、方向微调等 hard negatives。

### D4. Execution discrepancy / Recovery（真实反馈）

```
Previous prediction: object rises
Executed action: grasp + lift
Actual new observation: object stays on table
Target: discrepancy=grasp failed; next_action=reposition + retry
```

推理时 **Slow** 一次回复只出现语言未来预测，**交互后**才有 actual new image。训练可以把多轮执行历史转成有监督的多轮 dialogue；不要在单轮预测时泄漏后续真实观测。

## 5. 单一模型的快慢两种输出

**FAST `/no_think`**：`observation + task + history → progress + action`，低时延，标准结构化输出。

**SLOW `/think`**：`observation + task + history → {candidate_i, predicted_future_i, criterion_i}_{i=1..K} → choose → action`，只在困难/低置信度/失败时触发，K 初步取 2，短期 H 1–2 个关键事件即可。

**训练**：混合 D1 快模式 + D2 无选择的真实未来预测 + D3 慢模式比较 + D4 偏差纠正；可用一部分 SLOW 样本蒸馏动作目标回 FAST。不要把普通 Chain-of-Thought 的额外长度当作有效预测；与相同 token/候选计算量的 CoT/Best-of-K 对照。

## 6. 分阶段实验 / 最小验证 / 对照

| Gate | 工作 | Baselines / 必做消融 | 通过判据与失败定位 |
|---|---|---|---|
| G0 动作正确性 | 200–500 FineART episodes 的 action/schema/FK/IK/事件分段检查 | joint-text vs EEF-text；真实状态 vs 目标指令；单视角 vs 多相机 | 指令能解析/回放且误差可量化；否则先修动作接口 |
| G1 SFT | Qwen3.5-2B，FineART 子集、基础 CE 与 Number Loss；混合少量通用 VL | 原始连续 joint token、语义 action、仅 progress、无 progress | 格式与动作可执行性提高，OOD 轨迹/子任务指标改善，通用 VL 能力不大幅退化 |
| G2 未来预测 | D2 真正的 `o,a→future`；关系/接触/位姿/成功标签 | 无 action 的未来、打乱 action、平均未来、随机动作 | action-conditioned future 准确，跨动作差异真实，而不是复述任务模板 |
| G3 反事实决策 | 同起点 S 的 K=2 动作分支，在仿真中分别执行与验证；Slow 选动作 | direct FAST、自由 CoT、Best-of-K、无 future 的 reranker、oracle 排序 | action ranking 超过 50% 随机，**闭环 success 有真实增益**，比较相同预算的时延 |
| G4 纠错与 RL | 接真实执行后新观察，采集预测偏差并修正；AReaL Verified RL | SFT only、FAST/Slow、terminal vs process reward | 失败恢复率 / OOD success 改善；验证 reward 来自环境、无需模型自评 |

建议同时报告 `joint/EEF replay error`、`prediction F1 / calibrated success`、`paired future discrimination`、`task success`、`recoverability`、`latency + executed action steps`。已见任务/场景/物体/seed 与未见分布要单独拆分；若用某 benchmark 的 expert 轨迹训练，不能再声称该 benchmark **未见任务零样本**。

## 7. H800：我们能跑哪些仿真？

**研究资源确认：H800（不是 A800）。** H800 负责 GPU 训练/推理非常合适，但它是无 RTX RT Cores 的算力卡；需要渲染图像的仿真是否可本地跑，必须分引擎检查。

| 环境 | H800 环境上的判断 | 下一步 |
|---|---|---|
| **LIBERO / RoboCasa**（MuJoCo） | **可以优先在同一计算节点尝试** CPU 物理 + `MUJOCO_GL=osmesa` 软件离屏渲染，不要求 NVIDIA RT Cores；CPU/RAM 成为瓶颈，实时帧率需实测 | 先 1 episode reset→render→step→success；若 EGL 不可用切 OSMesa；与训练进程分容器 |
| **RoboTwin 2.0**（SAPIEN3 Vulkan） | 未验证 H800 的 Vulkan 图形支持；官方报告 A/H 系 GPU 偶发卡住，并建议尽量不用这些卡采集和评测；**不应认定开箱即用** | 检查驱动的 `graphics` capability、`vulkaninfo`、离屏 RGB 输出及 20 episodes 连续稳定性；失败则独立 RTX 主机 |
| **ManiSkill**（SAPIEN） | 物理可尝试，但完整 RGB + Vulkan 仍需兼容验证 | 可做状态先验/物理控制基线，不等同视觉训练已通过 |
| **RoboUniverse-10K**（Isaac Sim 5.1） | **官方不支持**无 RT Cores GPU；H800 本地不能作为可靠的主评测环境。个别 A100 实验成功非官方承诺 | 采用 RTX 4090/5090/L40S/RTX PRO 等单独视觉仿真节点；H800 提供推理服务，接口通过网络通信 |

**推荐两节点架构：** H800 `Model / SFT / AReaL RL / Qwen inference` ↔ (TCP/gRPC) ↔ `RTX Sim Worker` `reset/step/render/verifier`。先在 H800 CPU-rendered LIBERO 做流程 smoke test；跑 RoboTwin 和 RoboUniverse 优先借 RTX 节点而非调试非官方驱动。即使使用远程仿真，也不是“外包评测”：仍是我们控制的、记录 seed/config/动作的可复现实验。

官方参考：[Isaac Sim 5.1 requirements](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/installation/requirements.html)，[RoboTwin installation](https://robotwin-platform.github.io/doc/usage/robotwin-install.html)，[RoboTwin collection warning](https://robotwin-platform.github.io/doc/usage/collect-data.html)，[LeRobot RoboTwin](https://huggingface.co/docs/lerobot/main/robotwin)，[vla-evaluation-harness backends](https://github.com/allenai/vla-evaluation-harness/blob/main/docs/render-backends.md)，[verl-vla LIBERO headless](https://verl-vla.readthedocs.io/en/latest/data-collection/libero/installation.html)。

## 8. 还未解决，但必须先明确的问题（Decision Register）

| ID | 待定问题 | 验证方法 | 决策标准 |
|---|---|---|---|
| Q1 | FineART 的 `action` 是 absolute joint target 还是 relative delta？目标和实际关节有多少 lag？ | 读 LeRobot schema / processor / 数据片段，计算 `a_t ↔ q_{t+k}` | 确定动作语义与时序，否则停止数值标签生成 |
| Q2 | FineART 14D 和 RoboTwin 14D 是否兼容？ | URDF / 关节顺序、夹爪、EEF frame、IK 与 replay | 需目标本体动作重定向；不要按维数直接复制 |
| Q3 | FineART 的人工子任务是否能表示动作**后果**？ | 用后续真实帧构造 contact/object relation 和 success；人工抽检 | 不能把子任务文本误当未来真值；未来标签单独验证 |
| Q4 | 需要自建仿真吗？ | 先测 LIBERO/RoboTwin 既有 task 的 reset/branch/verification 覆盖 | 只有缺目标操作/微接触/可复位反事实/专有工作空间时才自建扩展 |
| Q5 | H800 能跑视觉仿真吗？ | OSMesa LIBERO 与 Vulkan RoboTwin 各 20 episodes smoke; monitor crash/throughput | LIBERO 优先，RoboTwin 无法稳定渲染就 RTX 远程节点 |
| Q6 | 真机数据应占主导吗？ | 固定总数据，真实-only、sim-only、混合；在独立 OOD env/真机上评测 | 目标真机性能由真实数据校准，不简单把数据小时数比例定为先验 |
| Q7 | 未来语言表征足以指导精细动作吗？ | 粗粒度 pick/place vs 插孔/接触任务；语言 vs 数值状态/未来图像条件对比 | 若语言不足，在未来描述中增加结构化数值或视觉 latent，不强说语言全覆盖 |
| Q8 | 同回复的 Slow Thinking 是否有用？ | 与同预算直接采样、普通 CoT、oracle-vs-predicted future 比较 | 必须提升真实 closed-loop success，且 token/latency 代价可接受 |
| Q9 | AReaL 多模态 RL 是否覆盖动态视觉输入？ | 跑多轮 image refresh、token/loss mask、重采样 reward 和 checkpoint sync | 不通过就先完成 SFT/离线 ranking，不提前上 RL |

## 9. 建议的执行优先级

**立即做**：FineART schema 与 14D→EEF 的正确性审计；Qwen3.5-2B 初始语义动作 SFT；H800 上 LIBERO 的 CPU OSMesa smoke test；选一组可验证的 `object moved / grasp established / task done` 标签，从真实轨迹抽取 `o,a→future`。这四件可并行。

**实验成立后**：接入目标机器人仿真的**同起点**双动作干预，建设可重复的 hard-negative 数据和 `/think` vs `/no_think` 闭环对照；必要时用 RTX 仿真节点。最后再考虑增量真实纠错数据和 AReaL verified RL。

**暂停**：未经实验证明的 9B/27B 全参数放大、独立 DINO-WM/MoT/视频生成 WAM、一开始自建大规模场景、把预计成功写成环境 reward。

## 10. 研究边界与最近工作

本方案不主张首次提出语言规划、动作条件预测或 reasoning dropout。直接相关： [nanoAstra](https://arxiv.org/abs/2611.29338)，[FineART](https://huggingface.co/datasets/lerobot/FineART)，[G0.5](https://arxiv.org/abs/2608.11739)，[Semantic World Models](https://arxiv.org/abs/2510.19818)，[ECoT](https://arxiv.org/search/?query=embodied+chain+of+thought&searchtype=all)，[ERVLA](https://arxiv.org/search/?query=ERVLA&searchtype=all)，[ThinkWorld](https://arxiv.org/search/?query=ThinkWorld&searchtype=all)。**核心可检验贡献**应是：已执行物理结果监督的语言未来、同起点反事实比较、同一 VLM 的快慢执行、执行后偏差纠正，且均对真实成功率带来可归因的增益。