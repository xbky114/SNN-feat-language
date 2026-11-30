# LIF 算子加速实现和验证

2026-11-14。使用当前 `spikeclip` 环境（PyTorch 2.0.1、SpikingJelly 0.14、Triton 2.0.0），没有安装或下载依赖。A100 80GB PCIe，物理 GPU1；不使用正在训练的 GPU0。

## 用法和兼容性

视觉模型支持 `neuron_backend='auto'|'torch'|'triton'`，默认 auto：支持的 CUDA FP16/FP32 输入使用 Triton，否则使用原 Torch 节点。显式 triton 遇到不支持的配置报错，不静默回退。语言分支继续使用 Torch。

Triton 融合整个时间序列的 charge/spike/reset 和反向传播，支持本项目的 decay_input=True、v_reset=0、detach_reset=True、Sigmoid surrogate。保持 tau、阈值、T8、每 batch reset、state_dict 键及已有 checkpoint；不改变模型结构。没有改变 SyncBN、优化器或 loss。Torch 路径仍可用于逐项对照。

FP16 按 eager Torch 中间算子的边界舍入，而不是整个时间步只保留一个FP32累加值。返回电压序列和最终状态保留梯度；支持同一图两次一阶 autograd.grad，以及跨调用状态传播。融合 backward 不支持二阶梯度，需要二阶梯度时选择 torch。

## 完整训练步测量

默认学生结构：embed384、4层、8头、T8、B64。教师为同结构随机权重 CLIP ViT-B/16（没有下载权重）；FP16 AMP、Adam AMSGrad、实际 alignment loss、完整前后向和 reset。GPU 驻留随机输入，**不含磁盘读取、数据传输、验证、checkpoint 和首次编译**。每项预热6步，测3组×16步，同步CUDA后按wall time计算。

仓库脚本复测的平均值：

| 路径 | Torch | Triton | 节省训练步时间 |
|---|---:|---:|---:|
| 包含教师前向 | 0.1931秒 | 0.0962秒 | 50.2% |
| 教师特征已在GPU中 | 0.1551秒 | 0.0618秒 | 60.1% |

这是计算基准，不是完整 ImageNet epoch 的实测收益。磁盘等待未解决时，实际收益可能小得多。cached_teacher 是直接返回GPU中的512维特征，未计缓存文件读取；并未在这个基准中预先缓存学生输入。

可复现脚本：

```bash
conda activate spikeclip
CUDA_VISIBLE_DEVICES=1 python scripts/benchmark_neurons.py
CUDA_VISIBLE_DEVICES=1 python scripts/benchmark_neurons.py --check_numerics
CUDA_VISIBLE_DEVICES=1 python -m pytest tests/test_neuron_acceleration.py tests/test_visual_encoder.py -q
```

脚本在每个backend/teacher模式下重新初始化相同权重，排除首次编译并输出每组结果；短窗口受机器负载影响，不保证逐次相同。

## 数值和行为验证

- FP32/FP16 节点：阈值1和0.5、非整除block的维度、非连续输入、初始张量状态、电压序列梯度、两次backward、跨调用状态梯度、reset后第二批。
- FP16真实 tokenizer 输入形状 `[8,64,48,32,32]`，包括阈值附近样本：spikes和膜电位序列与Torch逐bit相同。
- 默认完整学生B8：FP32、AMP的输出在本次样本中均逐bit相同。两组不同loss的参数梯度在AMP下也逐bit相同，不据此承诺所有输入都逐bit相同。
- 默认FP32配置（cuDNN TF32开启）下，参数梯度相对L2差约 `5.4e-4`；关闭TF32并启用确定性cuDNN后降到约 `3.6e-6`。说明差异受后续卷积/归约计算精度放大，不能把FP32默认运行宣称完全逐bit等价。未修改训练的全局TF32设置。
- 小型真实视觉模型：预训练、CE+KL微调、梯度夹角微调都测试连续两批；AMP采用初始scale64以避免小模型初始梯度的正常溢出跳步，确认权重确实更新且状态重置。
- tau3 FP32额外覆盖时电压差约1.2e-7；项目实际tau2的节点对照要求膜电位严格相等。

这些测试验证算子与现有训练路径兼容；尚未做完整训练的最终精度对照。
