# WM 云侧入口与旧任务共存

旧入口 `/opt/huawei/explorer-env/algorithm/ag_algo/startup.sh` 已从备份原样恢复，内容与权限一致。
旧任务保留原来的 `work_dir`、`run_shell_script` 和环境配置。
WM 的独立入口是 `algorithm/ag_algo/startup_wm.sh`，源文件维护在 `wm/scripts/startup.sh`，
后续只更新 WM 入口，不覆盖共享的旧 `startup.sh`。
任务代码继续放在 `wm`，框架源码仍在 `ms-swift`。

启动顺序：挂载路径检查 → 激活持久化环境 → 选择 CUDA 库与通信配置 → 切换 work_dir → 执行任务脚本。
启动过程不安装依赖、不更新源码、不下载模型。

WM 入口已通过真实环境 GPU 检查、FineART 脚本 dry-run 和当前 `eth0` 容器的双卡
BF16 / NCCL all-reduce。恢复旧入口后新增旧入口转接测试，共 18 项入口集成测试。
没有启动正式训练。WM 部署位置及旧入口恢复校验记录在
`wm_runtime/logs/cloud-startup-deployment.json`。

## 先检查环境

```bash
bash /opt/huawei/explorer-env/algorithm/ag_algo/startup_wm.sh --startup-help
bash /opt/huawei/explorer-env/algorithm/ag_algo/startup_wm.sh --startup-check
```

`--startup-check` 验证源码导入路径、运行库和单卡 BF16 反向传播，不需要设置模型和数据，
不进入训练。检查输出由平台采集到任务日志。

## 平台固定执行旧 startup.sh 时，单独配置 WM 任务

下面模型和数据路径是示例，需替换为已准备好的权重、转换后的 train/val JSONL。
只有 WM 新任务使用以下转接脚本；旧任务的配置不变。

```bash
export work_dir=/opt/huawei/explorer-env/dataset/ag_data/code/ms-swift
export run_shell_script=/opt/huawei/explorer-env/dataset/ag_data/code/wmLLM/scripts/startup_from_legacy.sh

export MODEL_DIR=/opt/huawei/explorer-env/dataset/ag_data/models/Qwen3.5-9B
export TRAIN_JSONL=/opt/huawei/explorer-env/dataset/ag_data/wm_runtime/data/processed/fineart_r0/train.jsonl
export VAL_JSONL=/opt/huawei/explorer-env/dataset/ag_data/wm_runtime/data/processed/fineart_r0/val.jsonl
export OUTPUT_DIR=/opt/huawei/explorer-env/dataset/ag_data/wm_runtime/outputs/fineart_r0_run01
export NPROC_PER_NODE=8
export DEEPSPEED=zero2

# 只检查路径并打印训练命令
bash /opt/huawei/explorer-env/algorithm/ag_algo/startup.sh --dry-run --max_steps 20
# 真正启动：平台入口保持原文件，仅 WM 任务选择自己的 run_shell_script
bash /opt/huawei/explorer-env/algorithm/ag_algo/startup.sh --max_steps 20
```

调用链为：旧 `startup.sh` → `startup_from_legacy.sh` → WM `scripts/startup.sh` → `train_fineart.sh`。
转接脚本会在 WM 子进程中清理旧入口强制注入的通信参数，再由 WM 入口重建配置、过滤旧 Python 库路径。
这些操作不修改父进程、旧入口文件或其他任务。可通过 `WM_RUN_SHELL_SCRIPT` 为 WM 选择其他任务脚本；
该变量不要指向转接脚本本身。仅检查完整转接链路时，把上面末尾参数改为 `--startup-check`。

若平台允许直接选择脚本，也可以执行 `startup_wm.sh`。此时 `work_dir` 默认为本地 Swift 仓库，
`run_shell_script` 默认为 `wm/scripts/train_fineart.sh`，两者可以省略。

默认 `NPROC_PER_NODE=1`，使用八卡需显式设为 8；脚本保留 `CUDA_VISIBLE_DEVICES`。
除 `--startup-help` 和 `--startup-check` 外，所有参数逐项原样传给 `run_shell_script`。
`run_shell_script` 支持绝对路径，以及相对 `work_dir` 的路径，路径可以包含空格。
入口用 `exec bash` 交接给任务脚本，保留任务退出码，不增加后台进程或日志转发管道。
`run_shell_script` 应指向具体任务脚本，不能指向平台入口自身。

## 通信与多机

- 默认 `WM_NETWORK_PROFILE=auto`：发现 `bond0` 时使用 cloud 配置；否则使用 default 配置。
- 自动网卡选择依次为 `bond0`、`eth0`，其他环境交给通信库自动选择。
  可用 `WM_SOCKET_IFNAME` 指定一个实际存在的网卡。
- 显式设置的 `NCCL_SOCKET_IFNAME`、`GLOO_SOCKET_IFNAME` 始终优先。
  自动填入 NCCL 时使用 `=bond0` / `=eth0` 精确匹配，GLOO 使用普通网卡名。
  这一规则针对直接进入 WM 入口的设置；旧入口会先覆盖自己的固定参数，转接脚本随后清理它们。
  经旧入口启动 WM 时，用 `WM_SOCKET_IFNAME` / `WM_NETWORK_PROFILE` 选网络，其他细分通信配置可放在 WM 任务脚本中。
- cloud 配置沿用原平台的 RDMA 默认值：`NCCL_IB_GID_INDEX=3`、`NCCL_IB_TC=128`、
  `NCCL_IB_HCA=^=mlx5_bond_0`、`NCCL_IB_DISABLE=0`、`NCCL_IBEXT_DISABLE=1`。
  每项都可以被任务环境变量覆盖。设置 `WM_NETWORK_PROFILE=default` 可关闭这组默认值的注入。
- 默认 `NCCL_DEBUG=WARN`；P2P / GDR 由 NCCL 根据拓扑选择，不再硬写 `NVL` 或 `AUTO`，
  用户显式传入的设置仍会保留。参见 [NCCL 2.27 环境变量说明](https://docs.nvidia.com/deeplearning/nccl/archives/nccl_2277/user-guide/docs/env.html)。

多机时，每个节点启动一次入口，并显式设置：

| 变量 | 设置 |
| --- | --- |
| `NNODES` | 总节点数，例如 2 |
| `NODE_RANK` | 从 0 开始，每个节点不同 |
| `MASTER_ADDR` | 所有节点可达的 rank 0 地址 |
| `MASTER_PORT` | 所有节点一致，默认 29500；同节点并发任务应使用不同端口 |
| `NPROC_PER_NODE` | 每个节点启动的训练进程数 |
| `OUTPUT_DIR` | FineART 任务各节点使用同一个共享盘绝对路径 |

入口在多机缺少 rank/master 地址、rank 越界或端口无效时提前报错。
它不根据平台专有变量猜测节点数和 rank；请在云任务配置中明确映射。

## 环境隔离与维护

新版移除了原入口注入的系统 Python 3.10 cuDNN 路径，启动时还会过滤继承自其他 Python 环境的
`site-packages` / `dist-packages` 动态库目录。当前虚拟环境中的 PyTorch 和 NVIDIA wheel 库目录优先；
宿主驱动、CUDA compatibility 目录以及其他非 Python 自定义库目录保留。

可通过 `WM_AG_DATA`、`WM_ROOT`、`WM_RUNTIME`、`WM_VENV`、`SWIFT_DIR` 覆盖路径。
虚拟环境及 Python 仍需保持构建时的绝对路径；更改挂载位置后按环境说明重建。

后续修改入口时，先修改 `wm/scripts/startup.sh` 并运行：

```bash
python -m pytest -q tests/test_cloud_startup.py
bash scripts/startup.sh --startup-check
```

验证后仅将源文件复制到 `algorithm/ag_algo/startup_wm.sh`；不要覆盖共享的 `startup.sh`。
当前开发容器只有 `eth0`，
本机检查无法代替云训练节点上的 `bond0` / RDMA 跨机验证。
