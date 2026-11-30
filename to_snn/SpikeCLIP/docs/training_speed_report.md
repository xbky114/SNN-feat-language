# SpikeCLIP 训练速度调查

本文为实现前的调查与估算。后续已实现 Triton 融合，实际计算收益和数值对照见 [实现结果](neuron_acceleration_results.md)，数据迁移与缓存验收见 [验收记录](training_acceleration_validation.md)。

2026-11-14。本次未修改训练代码、未安装或下载依赖、未移动数据、未干预 GPU0 的现有训练。官方资料和版本边界见 [来源笔记](training_speed_sources.md)。

## 结论和优先级

先解决机械盘随机读取，再做多时间步神经元融合。三张 A100 值得用，但数据供应必须跟上。当前没有证据表明普通梯度 all-reduce 是主要瓶颈。

以下节省均指时间减少，不是吞吐提高；不能相加。计算类收益以数据供应充分为前提。60 分钟只用作换算基准，不代表当前训练真实整 epoch 已经测完。

| 优先级 | 方案 | 时间节省估计/实测 | 60分钟对应 | 证据和条件 |
|---|---|---|---|---|
| 1 | 将 ImageNet 小文件放到 SSD，或顺序分片读取机械盘 | 当前慢速窗口预计 60%–70% | 18–24分钟 | .73–.80秒/batch 对比 .193秒纯计算和早期 .21秒日志；目标 .22–.30秒。尚未搬数据复测 |
| 2 | LIF 多时间步融合：当前环境先 CuPy，Triton另做受控迁移 | 计算充分时预计 25%–35% | 39–45分钟 | 带事件计时LIF约占52%，假定局部2–3倍加速；后端未安装/未测试 |
| 3 | 三 A100，每卡batch64 | 对单卡batch64预计 55%–60% | 24–27分钟 | 双卡实测1.74倍吞吐；三卡预计2.2–2.5倍，未实测；全局batch由64变192 |
| 4 | 冻结教师 image features 离线缓存 | 计算实测16%–21% | 47–50分钟 | 全流程step对照去掉教师forward；缓存读写开销和初次生成不包含 |
| 5 | 单卡batch64提高到128/196 | 单位样本计算实测18%/20% | 48–49分钟 | batch改变会改变更新频率和训练轨迹；仍需要数据供应 |
| 条件选项 | 多卡SyncBN改普通BN | 双卡计算实测13.7%；三卡暂估10%–20% | 48–54分钟 | 改变BN统计语义，不作为默认保语义优化 |

最值得实现的流程方案是：为固定CLIP预处理离线保存32×32学生输入和教师512维特征，再从SSD读取。它同时消除重复JPEG解码、224×224预处理/传输、teacher forward。当前代码只有固定CLIP图像预处理和bilinear缩小，没有随机训练增强，具备缓存条件。保持样本索引、标签、预处理版本和教师版本一致；若未来加随机增强，必须重新设计缓存。

FP16教师特征原始体积约1.31GB，32×32×3 FP16学生输入约7.87GB，合计约9.18GB（ImageNet训练集1,281,167张，不含索引/验证集/格式开销）。存FP16需要验证量化误差；若要求保持原FP32学生输入，学生缓存约15.74GB。不能把teacher缓存的16%–21%直接叠加到SSD方案的60%–70%。初次缓存需要完整遍历和teacher推理，应单独计时；200epoch可充分摊销，不适合把首个epoch收益冒充稳态收益。

## 现有训练和存储证据

现有进程为单卡 alignment，AMP开启、T8、batch64、workers4、20,019 batches/epoch。日志 `output/imnet/alignment/20261114-160030/train.log`：前段100到200batch约.21秒/batch；750到1100batch为258.3秒/350≈.738秒/batch；后续也在.73–.80秒附近。按此窗口外推训练循环约4小时/epoch，而早期窗口约70分钟。都不是完整epoch实测，验证/保存另计；当前日志elapsed只包含epoch训练阶段。

ImageNet真实路径 `/data/home/ztr/research/datasets/imagenet/train` 位于 `/data` 的 `/dev/sdb`，ROTA=1。三次1秒iostat样本：忙碌90.8%/93.2%/95.6%，读吞吐约11–12MB/s、320–331读IOPS、读等待8.5–9ms；同时多个DataLoader worker为D状态。这是机械盘随机读取瓶颈的强证据，但不能将全部wall time差额严格分解成I/O（日志窗口和基准不同）。

本机 `/newdata` 为SSD，调查时剩828GB；`/newdata_nvme`剩150GB。建议优先验证SSD，不贸然填满NVMe。仅修改软链接不能加速，链接目标的数据必须实际放在SSD。若保留机械盘，可用tar分片顺序读和buffer shuffle，但buffer shuffle不等于当前全局随机shuffle。[NVIDIA DALI官方reader说明](https://docs.nvidia.com/deeplearning/dali/user-guide/docs/operations/nvidia.dali.fn.readers.webdataset.html)

机械盘瓶颈未解决时，三卡同时随机读可能更慢；多加workers也不保证提高吞吐。此时神经元和teacher计算优化也可能几乎不改变epoch耗时。

## 计算基准方法与数据

使用现有spikeclip环境（torch2.0.1、SpikingJelly0.14、Triton2.0.0），GPU1单卡和GPU1/2双卡。没有使用正在训练的GPU0。默认学生结构完全相同；teacher为随机初始化但与CLIP ViT-B/16相同的视觉结构（768维、12层、12头、patch16、224输入、512投影）。随机输入在GPU内存中，测量的是计算性能，不是精度或真实数据吞吐。

每种模式预热4step、同步后计时12step，包含student前后向、teacher前向、实际alignment loss、Adam AMSGrad和AMP scaler、SNN reset；不包含数据读取/传输、文本特征生成、验证、checkpoint。单次短窗口，未给统计置信区间，最终优化验收需真实数据长窗口复测。CPU线程1。

| 单卡每batch样本数 | 完整step秒 | 缓存teacher模拟秒 | 完整吞吐img/s | 缓存节省 | 观察峰值allocated显存 |
|---|---:|---:|---:|---:|---:|
|64|0.193121|0.163005|331.4|15.6%|8.48GB|
|128|0.316345|0.251500|404.6|20.5%|16.14GB|
|196|0.472660|0.375285|414.7|20.6%|24.29GB|

缓存模拟直接返回GPU上512维张量，不包含缓存读取成本。单卡batch64→128单位样本时间降低18.1%，64→196降低20.1%。这些显存数字为该合成短基准的PyTorch allocated峰值，不是nvidia-smi总用量。

LIF额外计时：32个LIF节点，forward与full-backward hook用CUDA Event标记范围，预热后5step，完整步平均0.189701秒，LIF前后向范围合计0.098639秒，约52%。事件范围包含该区间的launch供给间隙，hook也可能有扰动；不能视作无误差的GPU算力分解。另一项逐shape独立微基准因破坏调度重叠、合计超过完整步，故不用于预测。

按52%比例，局部2倍对应总时间节省26%，局部3倍对应34.7%，所以建议给融合方案25%–35%的规划区间。这个数字不是已实现CuPy/Triton后的测量，也不能用于仍受磁盘限制的完整epoch。

## 三卡通信判断

三张均A100 80GB PCIe。拓扑：GPU0↔1/2为PXB，GPU1↔2为PIX，同NUMA0，未发现NVLink；查询时链路为PCIe gen3 x16。三卡性能不能直接照搬NVLink机器经验。

学生9,513,392参数，FP32梯度约38.05MB。teacher冻结，不同步teacher参数梯度。双卡38MB all-reduce，预热5次后30次平均3.467ms；其小于.193秒训练step很多，且普通DDP可与backward重叠。三卡该量级通信粗估4–8ms，仅用于量级判断，未测GPU0跨桥路径，也未测真实bucket重叠。[PyTorch DDP官方实现](https://raw.githubusercontent.com/pytorch/pytorch/v2.0.1/torch/nn/parallel/distributed.py)

双卡每卡64、全局128：

| 配置 | 秒/step | 全局img/s | 相对单卡64吞吐 |
|---|---:|---:|---:|
|SyncBN（当前代码）|0.222060|576.4|1.74×|
|普通BN|0.191651|667.9|2.02×|

学生有29处BN。SyncBN对照节省13.7%，包含同步归一化实现和通信的共同差异，不能全称为网络带宽损失。去掉SyncBN改变各rank统计和running stats，需要精度验证；保持原语义时不应直接删除。[PyTorch SyncBatchNorm官方说明](https://docs.pytorch.org/docs/stable/generated/torch.nn.SyncBatchNorm.html)

推估三卡每卡64约2.2–2.5倍于单卡64，即训练循环时间少55%–60%。这是弱缩放比较，全局batch增为192、每epoch更新次数减少。与已经加大batch到约192/196的单卡比较，更保守应预期约1.8–2.0倍吞吐（时间少44%–50%），并非额外再省60%。不是固定全局batch、相同训练轨迹的对照；当前脚本batchsize是每卡值，不能把三卡等同于完全相同优化过程。finetune的KL还是sum归约，调整batch更需检查loss相对尺度。

正角度gating微调还有独立问题：两组autograd.grad逐参数all-reduce，适合分桶，但当前默认负角度不走这个分支。本次不把它列为确定10%以上收益，因为没有该分支性能测量。预训练不存在这一问题。禁止用该分支的问题解释当前预训练慢。

## CuPy与Triton选择

当前旧clock_driven.MultiStepLIFNode的torch实现逐时间步执行；旧CuPy路径已经提供融合FPTT/BPTT。保留当前环境优先验证CuPy，需用户自行安装兼容依赖；本次没有下载。[官方多时间步融合教程](https://spikingjelly.readthedocs.io/zh-cn/0.0.0.0.14/activation_based_en/cupy_neuron.html)

Triton同样值得作为融合实现，但当前类没有backend='triton'，装有Triton不等于节点会使用它。官方新版API/环境要求已变化，应固定兼容版本进行受控迁移，或在当前栈实现匹配的专用算子。不能同时声称CuPy和Triton各省一遍25%–35%，它们针对同一部分。[SpikingJelly官方变更日志](https://spikingjelly.readthedocs.io/zh-cn/latest/changelog.html)

必须保持tau、threshold、reset、surrogate梯度、detach_reset、时间步T8和每batch状态reset；验证普通backward及gating两次autograd.grad。当前CuPy实现仅支持FP32/FP16，不能直接配BF16。没有证据显示为了Triton全面升级比小范围CuPy替换能多带来10%以上端到端收益。

实施顺序：SSD数据对照 → 神经元融合 → teacher/学生输入缓存 → 数据供应充分后的三卡扩展。batch128/196可作为允许改变batch时的快捷方案；SyncBN修改需要接受统计行为变化。AMP已经开启，不重复计为优化；无测量支持的NCCL环境变量微调、日志格式、泛化torch.compile开关不作为本次10%以上收益建议。

临时可复现脚本及原始输出位于 `/tmp/spikeclip-speed/`：bench.py/log、ddp.py/log、sections.py/log；lif.py/log仅为未用于预测的独立微基准。所有临时任务已结束。
