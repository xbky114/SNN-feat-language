# SpikeCLIP 训练速度：官方来源与兼容性核查

核查日期：2026-11-14。范围为只读代码/依赖检查与官方资料检索；未运行 GPU 工作、安装软件或修改训练实现。三张 A100、每 epoch 超过一小时是用户背景，不是本次测量结果。

## 已确认的代码路径

- `requirements.txt` 固定 PyTorch 2.0.1、SpikingJelly 0.0.0.0.14、NumPy 1.24.3。
- `model.py:3-11` 使用旧 `clock_driven.neuron.MultiStepLIFNode`，全局 `backend='torch'`；视觉 tokenizer、attention 和 MLP 多处使用该节点。当前环境的 0.14 包源码 `clock_driven/neuron.py:736,833-870` 确认 Torch 分支按 T 循环，CuPy 分支使用 `MultiStepLIFNodePTT.apply`。
- `vision/alignment_ft/runner.py:110-150`：启用 angle gating 的 finetune 绕开 DDP wrapper，分别计算 CE/KL 两组梯度，再逐张量 all-reduce。设可训练参数张量数为 P，则每步有 2P 次显式梯度 collective，且发生在两次梯度计算之后。alignment 和关闭 gating 的 finetune 走普通 backward/DDP。
- `runner.py:236-242` 自动将多卡 CUDA 模型改为 SyncBatchNorm，AMP 默认开启。不能把“开 AMP/DDP”算作尚未启用的优化。

## 数据管线优先级（结合主调查补充）

主调查已观察到当前任务实际为单卡、机械盘高忙碌且吞吐低、DataLoader worker 存在 D 状态。这些证据使数据存储成为优先方向；本子任务没有独立复测。先将相同文件布局放到可用 SSD/NVMe 做对照，比立即迁移整个预处理框架更容易隔离原因。只有磁盘瓶颈解除后，GPU 内核优化的收益才更可能反映到 epoch 时间。

如果机械盘必须继续使用，可研究将小 JPEG 文件打包为 tar 分片、顺序读并在内存 buffer 打乱。NVIDIA 官方明确说明 WebDataset tar 格式能减少机械盘/网络文件系统 I/O 次数并帮助预读；当前 DALI 文档支持 shard-order shuffle，同时保持各 tar 内顺序读取。buffer shuffle 不等价于原全数据随机排列，需创建分片时打乱样本，保持类别映射、分布式分片、epoch 样本数和最后一批处理正确。[NVIDIA DALI WebDataset reader](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/operations/nvidia.dali.fn.readers.webdataset.html)

DALI 的 CPU/GPU 图像处理属于第二步探索；仅换 JPEG 解码器不会消除机械盘随机寻道。需要验证 CLIP resize/crop/normalize 的输出与现有处理一致，并选与旧 PyTorch/CUDA 栈兼容的明确 DALI 版本。本文只核实当前官方 API，不声称其可直接安装到锁定的旧环境。[NVIDIA DALI file reader](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/operations/nvidia.dali.fn.readers.file.html)

## 两个计算与通信候选

### 1. gated finetune 的梯度通信合并

将 CE、KL 各自按 dtype/device 分桶、扁平化，再对桶 all-reduce 并除 world size，有机会削减大量小 collective 的启动开销。必须保持“先跨 rank 平均每组梯度、再算全局梯度夹角、通过时只提交 CE 梯度”的当前语义；不能改为平均各 rank 的局部夹角，也不能擅自关闭 gating。

这是由代码推导的候选，尚无端到端加速数据。PyTorch 的 DDP 原理就是分桶和通信/反向重叠；2.0.1 明确不支持以 `autograd.grad` 代替 `.grad` 累积，因此不能只把当前 gated 分支换成普通 DDP。`bucket_cap_mb`、`gradient_as_bucket_view`、`static_graph` 均不会自动优化这段手工 all-reduce。[PyTorch 2.0.1 DDP 源码与文档](https://raw.githubusercontent.com/pytorch/pytorch/v2.0.1/torch/nn/parallel/distributed.py)、[PyTorch 官方 DDP 论文](https://arxiv.org/abs/2006.15704)

NCCL 官方说明，聚合集体操作可减少启动延迟；该能力从 NCCL 2.2 开始存在。但 C API 的 group calls 不等于当前 PyTorch 已自动合并循环；在旧栈上直接通过 Tensor flatten/bucket 设计更容易审查，仍需计入打包、解包和额外内存开销。所有 rank 必须保持 collective 顺序一致。[NCCL Group Calls](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/usage/groups.html)

### 2. 保持 0.14 的 MultiStepLIFNode，验证 CuPy 后端

这是比整体升级 SpikingJelly 更小的替换面：保留同一节点、tau=2、decay_input、threshold（attention 部分为 0.5）、reset、Sigmoid surrogate、detach_reset=True、T 与每 batch reset 逻辑，只选择 CuPy 执行。旧官方节点源码展示两条路径，0.14 官方教程解释了多时间步融合 FPTT/BPTT 的实现。[旧 clock_driven 官方源码文档](https://spikingjelly.readthedocs.io/zh-cn/0.0.0.0.12/_modules/spikingjelly/clock_driven/neuron.html)、[0.14 CuPy 内核教程](https://spikingjelly.readthedocs.io/zh-cn/0.0.0.0.14/activation_based_en/cupy_neuron.html)

注意旧源码网页版本是 0.12；0.14 的适用性另由本机已安装 0.14 源文件确认，不能把 0.12 网页冒充 0.14。当前包 `clock_driven/neuron_kernel.py:697-704` 仅接受 FP32/FP16，其他 dtype 抛 `NotImplementedError`。因此 A100 支持 BF16 不代表此 CuPy LIF 内核支持 BF16。切换必须验证 forward、膜电位 reset、输入/参数梯度和连续两个 batch；尤其当前 finetune 会对同一图调用两次 autograd.grad，需要覆盖此路径。

CuPy 不在本仓库 requirements 里。候选依赖要匹配真实 Python、CUDA runtime/toolkit、驱动和 NumPy；不能直接安装最新版。CuPy 12.3 官方矩阵包含 Python 3.10、NumPy 1.24、CUDA 11.8，适合作为旧栈的兼容性调查起点，不代表已验证与本项目完整兼容。当前 CuPy 14 的支持矩阵以 CUDA 12/13、NumPy 2 为主，与本仓库锁定依赖不同。[CuPy 12.3 安装矩阵](https://docs.cupy.dev/en/v12.3.0/install.html)、[CuPy 当前安装矩阵](https://docs.cupy.dev/en/stable/install.html)

## Triton 和新版 API 的边界

不能把 `model.py` 的 backend 字符串直接改成 `triton`：本机旧 MultiStepLIFNode 没有该分支。官方 2.0 变更日志记录新兼容代际要求 Python >=3.11、torch >=2.6，且新版移除旧 backend 参数/CuPy provider，改为设备驱动的实现选择。早期 V2 prerelease 中的 `backend='triton'` 示例与当前 2.0 API 也不同。若探索 Triton，应固定明确版本/commit，整体审查 activation_based 节点、step mode、surrogate 默认值、reset、dtype 与 checkpoint 兼容性；这是环境和神经元迁移项目，不是现有栈的立即开关。[SpikingJelly 官方 Changelog](https://spikingjelly.readthedocs.io/zh-cn/latest/changelog.html)

Triton、CuPy 或 torch.compile 的神经元 microbenchmark 倍数不能当作 SpikeCLIP epoch 倍数。本次未找到能直接证明“三 A100、该代码、该 batch/T/数据管线”节约超过 10% 的官方基准。

## 超过 10% 的判断方式

令待优化部分占原 epoch 非重叠关键路径比例 f、该部分加速 r 倍，则时间节约上限估计为 `f*(1-1/r)`，端到端倍数为 `1/(1-f+f/r)`。例如局部 2 倍只有在 f>20% 时才可能节约超过 10%；局部 4 倍需要 f>13.3%。这是 Amdahl 定律计算，不是实测预测；通信/计算重叠、额外拷贝与等待会降低收益。

| 候选 | 超过 10% 的条件 | 当前证据 |
| --- | --- | --- |
| gated 梯度分桶 | 小 collective 启动和等待在关键路径占比足够大 | 有明确 2P 次调用的代码证据，尚无时间占比 |
| CuPy LIF | Torch LIF 前后向占比足够大，融合后收益超过启动/分配开销 | 有 Python 时间步循环与融合实现证据，尚无模型实测 |
| DDP 常规参数 | 普通 DDP 分支通信/梯度拷贝确实是瓶颈 | 对 gated 主路径无效；不能承诺 10% |
| NCCL 拓扑修复 | 三卡链路存在异常回退或错误选择 | 尚无拓扑证据；不是默认调参建议 |
| 移除 SyncBatchNorm | 同步确为瓶颈且接受归一化语义变化 | 不是保语义的默认优化 |

NCCL 应先观察实际版本、拓扑与日志，再决定是否调环境变量；官方警告长期保留调试/强制参数可能导致更差性能。不能在未确认三卡是 NVLink 还是 PCIe、是否跨 NUMA 前强推 `NCCL_P2P_DISABLE`、`NCCL_ALGO` 等设置。[NCCL 环境变量官方说明](https://docs.nvidia.com/deeplearning/nccl/user-guide/docs/env.html)

后续基准应保持样本数、全局 batch、T、精度和 loss/gating 语义相同，预热并排除首次 JIT，按最慢 rank 的同步 wall time 比较；分开报告训练循环、验证、checkpoint 和总 epoch。至少比较固定短窗口的多次重复及完整 epoch，再接受“总时间下降超过 10%”的结论。现有 epoch 内日志的 elapsed 在验证前，不能替代含验证/保存的完整 epoch 时间。
