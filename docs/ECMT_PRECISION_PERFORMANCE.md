# OWLv2 ViT-B/16 的 ECMT 精度与 A100 算子优化

## 本机结论

同一份 FP16 ANN 可以生成可用的 SNN。权重的存储精度、图像输入的精度和时间递推的计算精度可以独立选择。保留原 FP32 递推顺序、融合中间状态更新的原型在两组真实 FSOD 输入上都约 **1.20×**，所有 prompt、时间步和层级的指标完全一致，已采的中间脉冲和视觉读出逐字节相同。另一个定制 attention 原型达到 **2.94×**，逐步发放和 AP50 均发生变化。它可用来研究更快的近似算法，正式评测的等价替换应先采用保守融合。[逐运行比较 JSON](../results/ecmt_precision_research/comparison.json) · [本地复现包（代码、图像 ID、逐步指标、脉冲采样）](../results/ecmt_precision_research/benchmark.zip)

### 这些 SNN 从哪里来

本轮只调用一次转换。Google 的 FP32 OWLv2 B/16 ensemble 权重加载后，整座 ANN 转 FP16。用其 Flash Attention 前向做 ECMT 校准。转换器产出的是“FP16 来源权重升回 FP32”的视觉塔。保存前关闭复制到视觉塔里的 ANN Flash 分支，使 SNN 执行原有的 ECMT 时间补偿和发放。之后每项试验均重新加载这份产物，只替换表中指定的运行方式。没有为每个方案重训或重校准。[实验 SNN 权重](../results/ecmt_precision_research/fp16-source.pt) · [权重来源、文件 SHA-256 和图像 ID](../results/ecmt_precision_research/provenance.json)

仓库的 `get_snn.py` 目前仍独立加载默认 FP32 ANN，先运行一次 FP16 的 `eval_ann.py` 并不会让后续转换自动继承其 dtype。[转换入口](../get_snn.py) · [转换实现](../to_snn/ECMT/converter.py)

重新读取保存的产物后，199 个视觉参数张量均为 FP32，12 个 attention block 都已关闭 ANN Flash 路径，产物指纹与校准日志一致。以下所有对照共用同一来源。要测量来源 ANN 从 FP32 舍入到 FP16 后单独造成多少检测精度变化，还需要同图、同校准集和同一 SNN 后端的独立双转换实验。

### 此前各项对比的来源

| 先前实验 | 权重和比较方法 |
|---|---|
| ANN 的 FP16/BF16 和 Flash | 从同一 FP32 ANN 复制模型，比较 FP32 显式 attention、FP16/BF16 显式 attention、FP16/BF16 Flash。在相同的 128 张 FSOD 图上用 basic prompt、batch 32 测速和 AP，另对其中两张图比较检测输出误差。 |
| 三种 prompt 共享视觉 | 比较逐个 prompt 跑完整视觉塔和共用一次视觉前向，核对三份指标。ANN 用 96 张图、batch 32。SNN 来自 FP32 ANN，用 16 张图校准，2 张图、batch 1、T=8 测试。 |
| 早期 SNN 单次 GEMM 和逐层调度 | 用上一行的 FP32 来源 SNN 和相同两张图，在 basic、T=64 下比较原始矩阵补偿与代数重写，再分别比较默认 batch 1 与逐层 batch 2。这组测速的两张图也在当时的 16 张校准图中，不能用于评价泛化。 |
| OOM 排查和提交前的 CLI 回归 | OOM 排查用 FP32 来源 SNN 和两张校准图。功能提交前的 CLI 回归用 FP32 来源 SNN、五张临时校准图，另外两张图对比旧版评测。 |

早期性能驱动存于复现包的 `earlier/`。本次 FP16 来源实验的校准图与两组评测图彼此不重叠。[实验复现包](../results/ecmt_precision_research/benchmark.zip)

### 固定 FP16 像素，比较 SNN 精度

同两张图，batch 2，T=64，全部三种 prompt。FP16 权重常驻一行对每个视觉参数检查实际存储 dtype，在线性、卷积和 LayerNorm 计算时升回 FP32，使用保守融合。混合精度一行使用 FP16 嵌入和线性投影、FP16 跨模块信号、FP32 膜电位/阈值判断/累计矩阵和非线性差分。全 FP16 一行将视觉历史、乘积写回和差分也改为半精度。CUDA 核的局部寄存器及归约仍可使用 FP32。两条半精度激活路径都修正了原有的 TwoSide 重置问题。各方案逐步读出和评测流程相同。

| 运行方式 | 秒 | 加速比 | 峰值 GiB | 全步 AP50 平均绝对偏差（百分点） | 末步 AP50 最大绝对偏差（百分点） |
|---|---:|---:|---:|---:|---:|
| FP16 来源权重升到 FP32，原始 ECMT | 74.61 | 1.00× | 17.89 | 0.00 | 0.00 |
| FP16 权重常驻、使用时升到 FP32，保守融合 | 62.55 | 1.19× | 14.32 | 0.00 | 0.00 |
| FP16 投影和层间脉冲、主要状态 FP32 | 76.39 | 0.98× | 16.38 | 9.34 | 17.98 |
| FP16 视觉激活和时间状态 | 39.11 | 1.91× | 7.35 | 15.43 | 24.83 |

FP16 输入和常驻 FP16 权重、FP32 递推加保守融合这一组合在两张图上为 62.55 秒，所有逐步检测指标一致，采样脉冲和采样读出逐字节一致。其加速比同时包含算子融合的收益，不可单归因于权重存储。

进度消息中早先报告的全 FP16 末步最大差值 49.75 个百分点，同时包含了输入像素舍入。上表采用同像素参考。单独只把预处理像素舍入 FP16，其余保持参考路径，末步最大差值为 33.25 个百分点，说明在此阈值系统中，参考输入的 dtype 也会实质影响对照。表中的偏差取绝对值，不代表全数据集的下降。[逐运行比较 JSON](../results/ecmt_precision_research/comparison.json) · [本地复现包（代码、图像 ID、逐步指标、脉冲采样）](../results/ecmt_precision_research/benchmark.zip)

后续逐张量追踪确认，全 FP16 在这两张图的 T=64 实验中出现了注意力累计乘积溢出，概率神经元会将部分 NaN 膜电位表现为零脉冲。解读上表时应计入这项失效。[发放边界、内部溢出与配对干预](ECMT_THRESHOLD_PRECISION.md)

### 固定算子输入策略，比较 GPU 实现

以下各行均接收同一批预处理 FP32 像素。FP32 对照仍然使用相同的 FP16 来源权重。全步偏差对 3 个 prompt × 3 个层级 × 64 步做平均，末步偏差取最后一步的 9 个 AP50 的最大绝对差。仅压缩膜电位的方案使用独立的 FP16 状态写回缓冲区，并在每步核对其 dtype。

| 运行方式 | 秒 | 加速比 | 峰值 GiB | 全步 AP50 平均绝对偏差（百分点） | 末步 AP50 最大绝对偏差（百分点） |
|---|---:|---:|---:|---:|---:|
| 原始 ECMT | 74.17 | 1.00× | 17.88 | 0.00 | 0.00 |
| 保持原有乘加次序，融合更新 | 61.96 | 1.20× | 14.47 | 0.00 | 0.00 |
| 自写行 softmax 与概率神经元 | 66.35 | 1.12× | 16.79 | 10.52 | 58.25 |
| 前缀 QK/AV 与单份大历史 | 25.26 | 2.94× | 5.23 | 11.00 | 8.42 |
| 开启 cuBLAS TF32 | 59.45 | 1.25× | 17.88 | 12.60 | 33.25 |
| 仅线性层使用 FP16 GEMM | 70.33 | 1.05× | 17.73 | 11.30 | 33.25 |
| 仅 TwoSide 的膜电位和累计发放以 FP16 存储 | 73.21 | 1.01× | 16.51 | 14.53 | 41.50 |

**保守融合**继续调用 cuBLAS 的原始 QK/AV 矩阵乘和 PyTorch 原生行 softmax。首步复用同一个矩阵乘结果，后续五项乘积保留原有运算次序。两个 Triton 核融合累计乘积更新和时间差分的逐元素读写，明确保留舍入。缓存上一时间步经过缩放的原生 softmax 输出，用一个核完成当前概率补偿、阈值判断和膜电更新。这样减少重复归约和对整张注意力矩阵的访存。**单份大历史**使用 Q/K/V 前缀和，每步用一次 QK、一次 AV，再用行 Triton 核完成归一化和概率脉冲更新，跨步保留一张概率累计矩阵。这个原型仍会物化当前 QK 分数，尚未实现完整的 SRAM 分块 QK/AV。启用 TF32、改变 softmax 的归约顺序、重写矩阵补偿都可能在阈值处改变发放。[逐运行比较 JSON](../results/ecmt_precision_research/comparison.json) · [本地复现包（代码、图像 ID、逐步指标、脉冲采样）](../results/ecmt_precision_research/benchmark.zip)

### 换图复核与 batch 大小

独立的 8 张图、34 个有效 GT、batch 4、T=16。这里所有方案都接收相同的 FP16 像素。不能把不同 T 的每秒图数直接比较。

| 运行方式 | 秒 | 加速比 | 峰值 GiB | 全步 AP50 平均绝对偏差（百分点） | 末步 AP50 最大绝对偏差（百分点） |
|---|---:|---:|---:|---:|---:|
| 原始 ECMT | 69.51 | 1.00× | 33.03 | 0.00 | 0.00 |
| 保守融合 | 57.82 | 1.20× | 26.20 | 0.00 | 0.00 |
| 单份大历史 | 23.37 | 2.98× | 7.73 | 6.89 | 11.75 |
| FP16 视觉激活和时间状态 | 36.06 | 1.93× | 13.31 | 6.47 | 18.17 |

同一保守内核、这 8 张图和 16 步，batch 2 为 59.13 秒、13.47 GiB，batch 4 为 57.82 秒、26.20 GiB。这次扩大 batch 的吞吐提升约 2.3%。四图 batch 在 T=16 的逐层调度下实测可用，默认调度、T=64 的四图 batch 和最大可用 batch 仍需分别测量。正式采用前，可用代表性校准集生成权重，在 FSOD 和 iNatLoc 的独立评测集检查三种 prompt、各层级和所有报告时间步。如果目标是维持现有实验语义，应先验证严格版本的逐步一致性。若允许近似，需要明确可接受的检测精度偏差，再比较重新校准后的任务指标。[逐运行比较 JSON](../results/ecmt_precision_research/comparison.json) · [本地复现包（代码、图像 ID、逐步指标、脉冲采样）](../results/ecmt_precision_research/benchmark.zip)

## A100 实验方法

使用 OVD 提交 `8c98aa9`、A100 80GB PCIe、PyTorch 2.1.2+cu121、Triton 2.1.0，以及仓库固定版本的 Google OWLv2 B/16 ensemble。先运行 ANN 的 `enable_fp16_flash_attention()`，用真实 FP16 权重、图像和 Flash 前向校准 16 张 FSOD 图像，随后在 SNN 产物上关闭复制过来的 Flash 开关。所有变体复用这一份校准阈值和已经舍入的权重，来源指纹为 `910126aa93bab5586deb83564bcf6b22d6447a5aa0303fa3366b66f750371c53`。所有实验使用 FP32 rate 读出，再投给同一份 FP16 检测头和文本塔。对照中 cuBLAS 的 FP32 matmul TF32 开关关闭，cuDNN TF32 和 FP16 GEMM 的 reduced-precision reduction 保持环境默认开启。

从 FSOD 的图像顺序用 PyTorch 种子 2026 生成无放回排列。这些是 FSOD 测试分割中的互斥小样本，用于数值诊断和测速。前 16 张校准，索引 32–33 的两张作为 T=64 主实验，索引 64–71 的另外八张作为 T=16 复核。两张主实验图共有 3 个有效 GT。AP 的小数值变化或大幅跳变都不能直接外推为全数据集的精度变化。执行使用逐层跑完 T 步再释放状态的调度，以便同卡比较 batch 2 和 4。正式脚本当前仍按时间步经过整塔。三种 prompt 共用一次视觉计算，每个时间步都运行检测头，并分别统计匹配和 AP。先在同形状做 T=2 预热，再计包含数据读取、prompt 编码、全部指标计算的同步墙钟时间。计时排除模型装载和校准。表中为单次时间和 PyTorch 峰值已分配显存。

主实验有两种输入边界。比较 FP16 状态和混合精度时，对照先把相同图像舍入到 FP16，再升回 FP32 进入参考视觉塔。比较自定义 FP32 算子时，各方案接收相同的原始预处理 FP32 图像。额外的八图复核中，各方案都从完全相同的 FP16 像素开始。脉冲采样每步在第 1、6、12 层的 QKV 输入和概率神经元各读取 4096 个固定位置。读出特征也取相同数量的位置。相对 L2 是拼接所有时间步后的误差范数与参考范数之比。脉冲、检测结果和耗时都来自同一次运行。

### 时间花在何处

在 batch 2、T=6 的 FP32 参考路径用 CUDA 事件围住实际算子，端到端 6.98 秒。QK 补偿 1.83 秒，AV 补偿 1.69 秒，占总墙钟约 50.5%。Softmax 补偿 0.94 秒，概率神经元 0.35 秒，合计约 18.4%。所有线性层和 patch 卷积在这次视觉塔计时中合计 0.43 秒。这里的占比包含首步，仅用于定位优化方向。T=64 时两个补偿矩阵乘模块在每个 block 共有 634 次 batched matmul，12 层共 7,608 次，单靠把固定权重的 MLP 和投影降到 FP16 触及的时间很有限。

概率脉冲在上述三层抽样位置的平均非零比例分别为 3.70%、4.30%、6.85%，但累计到第 64 步的概率脉冲和已有 29.37%、16.04%、23.36% 非零。QKV 输入的对应瞬时非零比例分别为 16.64%、52.92%、70.39%。若尝试稀疏 AV，必须测实际索引/压缩和访存开销，并单独处理越来越密的历史操作数。不能用脉冲稀疏度直接换算 GPU 加速比。

## FP16 ANN 可以作为转换起点

可以用已经舍入到 FP16 的 ANN 权重校准和转换，再用 FP32 运行 SNN 的时间递推。把这些权重升回 FP32 能保留现有数值，无法恢复舍入前的权重。还可以只让卷积和线性投影在 FP16 下运行，将其输出转回 FP32 后进入补偿和神经元。这两种实验分别回答“权重和校准的精度有多大影响”和“运行时哪些运算可以降精度”。[转换器](../to_snn/ECMT/converter.py) · [PyTorch 数值精度说明](https://github.com/pytorch/pytorch/blob/v2.1.2/docs/source/notes/numerical_accuracy.rst)

在当前 OVD 基线 `8c98aa9`，`eval_ann.py --precision auto` 在支持的 CUDA 设备上将检测器转为 FP16，并启用视觉 Flash Attention。`get_snn.py` 独立加载同版本检测权重，以默认 FP32 显式视觉塔校准。转换器复制视觉塔，替换模块后执行 `model.float()`。`eval_snn.py` 使用独立加载的 ANN 检测头和文本塔。跑过 FP16 ANN 评测不会改变下次转换的权重或校准精度。[ANN 入口](../eval_ann.py) · [转换入口](../get_snn.py) · [SNN 入口](../eval_snn.py) · [检测器](../detectors/owlvit.py)

| 张量或运算 | OVD 基线行为 | 可单独验证的改动 |
|---|---|---|
| 权重和校准 | 校准图按模型 dtype 输入，普通神经元采样转 FP32 后计算分位数，Softmax 神经元使用固定阈值。 | 将视觉副本的权重舍入 FP16 再升回 FP32，可隔离权重误差。另用 FP16 显式前向校准同一图集，比较阈值、每步输出和检测指标。 |
| patch 投影、Q/K/V、输出投影、MLP | FP32 权重与激活。 | 使用 FP16 权重和输入，显式控制点积累加精度，在投影输出与时间状态之间转换 dtype。累加用 FP32 和乘法结果以 FP32 写回是两个选择。 |
| LayerNorm、QuickGELU、Softmax 的补偿 | 输入总和、非线性计算和相邻步之差使用 FP32，结果按调用方输入 dtype 返回。 | 首先保留这部分 FP32，包括归一化参数和行归约。也可缓存上一步函数值以省一次函数计算，须计入缓存字节数。 |
| QK、AV 的补偿 | 按首个操作数选择状态精度，半精度输入会升为 FP32，累计左右矩阵、乘积历史和差分，再转回左操作数 dtype。 | 独立试验低精度矩阵乘的输入，保留 FP32 输出、累加和差分，对比严格 FP32 参考。 |
| TwoSide、逐步读出与检测头 | 全 FP32 路径上，膜电位、累计脉冲、比较边界、输出、流式读出和 ANN 检测头均用 FP32。编码器按输入精度更新。 | 保留 FP32 阈值、积分和判定，再选是否压缩脉冲传输。给编码器 FP32 输入并固定检测头和文本嵌入，可分辨视觉误差。 |

精度表依据本仓库的 [ECMT 校准与替换](../to_snn/ECMT/converter.py)、[时间补偿](../to_snn/ECMT/state.py)、[TwoSide](../to_snn/neurons/two_side.py)、[编码器](../to_snn/coding.py) 和 [视觉读出](../detector_with_snn_visual.py)。CUDA 12.1 的 `cublasGemmEx` 支持 FP16 操作数、FP32 计算和 FP32 输出。PyTorch 2.1 中 FP32 矩阵的 TF32 设置、卷积的 TF32 设置以及半精度 GEMM 的降精度归约设置都应随实验记录。将整个递推放进 autocast 会影响其中满足条件的矩阵乘，即使传入 FP32 张量。[cuBLAS GEMM 类型表](https://docs.nvidia.com/cuda/archive/12.1.0/cublas/index.html#cublasgemmex) · [PyTorch 2.1 精度选项](https://github.com/pytorch/pytorch/blob/v2.1.2/docs/source/notes/numerical_accuracy.rst) · [PyTorch autocast 算子表](https://github.com/pytorch/pytorch/blob/v2.1.2/docs/source/amp.rst)

**执行 SNN 前必须关闭产物里继承的 ANN Flash 分支**，使 QK、Softmax、概率神经元和 AV 都经过显式转换位点。校准可以使用来源 ANN 的 Flash 路径，本次实验中普通神经元的校准钩子仍能取到 Q/K/V 与线性输入，概率神经元使用配置中的固定阈值。当前 `enable_fp16_flash_attention()` 把整座检测器转半精度并设置每层分支，直接传给转换器会把这个分支也复制到产物里。转换产物还校验检测器指纹，指纹包括张量 dtype 和内容。实验应记录原检查点指纹、舍入策略和校准前向精度，以便用正确的检测头加载。[视觉前向](../detectors/owlvit_visual.py) · [指纹与精度切换](../detectors/owlvit.py) · [转换工厂](../to_snn/__init__.py) · [产物校验](../detector_with_snn_visual.py)

## CLIP 保留 FP32 的原因

同级 CLIP 仓库的 `1aa2517` 将 OpenAI ViT-L/14 的 ECMT 产物改成 FP32，配套规格和源码注释将原因定位到 **T=128 时，补偿差分和矩阵乘积丢失小的逐步增量**。来源权重可为 FP16，文本塔也可保留 FP16。该提交还同时改了该模型的 FC2 神经元阈值，直接比较提交前后的最终结果会混合两种效应。提交没有给出 OWLv2 B/16 在 FSOD 或 iNatLoc 上的 FP16 精度损失。可复查 `git -C ../SNN-feat-language show 1aa2517`。[CLIP 转换器](../../SNN-feat-language/to_snn/ECMT/converter.py) · [CLIP ECMT 规格](../../SNN-feat-language/docs/ECMT_SPEC.md)

非线性补偿令输入累计和为 $S_t$，每步输出 $t f(S_t/t)-(t-1)f(S_{t-1}/(t-1))$。时间越长，两项可能越大且越接近。例如 FP16 在 128 到下一个较大可表示数的间距是 0.125，先将 128.03 与 128 各自舍入为 FP16 再相减，差值就变成零。阈值比较还会把连续的小数值误差变成离散的发放变化。ECMT 原论文用前缀期望描述算法。作者公开的 SNN 分类评测实际启用了 CUDA autocast。论文给出的 ImageNet 分类精度与按操作计数估算的能耗，各自回答的问题都不同于 OWLv2 的检测指标与 A100 墙钟耗时。[ECMT 论文](https://arxiv.org/html/2502.21193v1) · [作者的补偿算子](https://github.com/h-z-h-cell/Transformer-to-SNN-ECMT/blob/e449e919d645c3a0fe4b3008f0d9e1e3137315b7/trans_utils.py#L115-L169) · [作者的 SNN 评测](https://github.com/h-z-h-cell/Transformer-to-SNN-ECMT/blob/e449e919d645c3a0fe4b3008f0d9e1e3137315b7/engine_for_finetuning.py#L44-L70)

**直接对当前产物调用 `.half()` 还有可复现的状态错误。** TwoSide 为 FP16/BF16 输入创建 FP32 的膜电位，却用 `mem.dtype != x.dtype` 判定是否重置。连续半精度调用时每步都会重新初始化。融合条件也要求二者同 dtype，导致该路径回到 eager 并创建带阈值维的中间量。现有 Triton 核按输入 dtype 舍入充电值和比较边界，脉冲和两份新状态均以输入 dtype 分配。支持混合精度需要一起修改状态兼容判断、核的运算和状态输出类型。[TwoSide 调度](../to_snn/neurons/two_side.py) · [Triton 实现](../to_snn/neurons/_two_side_triton.py)

最小复现用 PyTorch 2.1.2 在 CPU 上运行 `TwoSide(1., 1., 1, fused=False)`，连续传入两次标量 0.25。FP32 输出依次为 0 和 1，步数到 2。FP16 和 BF16 均输出 0 和 0，步数都停在 1。当前 FP32 产物不触发该问题。[复现对应的状态判断和阈值条件](../to_snn/neurons/two_side.py)

## A100 上的计算量和状态大小

OWLv2 B/16 使用 960×960 图像、12 层、12 个头，包含 CLS 后有 $N=3601$ 个 token，每头宽度为 64。batch 为 1 时，一张 `[1,12,3601,3601]` 的 FP32 注意力张量包含 155,606,412 个元素，占 593.59 MiB。每个 block 跨步保留五张这种大小的张量，即 QK 的累计乘积、Softmax 的累计输入、概率神经元的膜电位与累计输出，以及 AV 的累计左操作数。仅这五种状态在 12 个 block 就占 **34.78 GiB**。这是按当前张量形状计算的常驻容量，进程峰值还包含模型、其他状态和中间结果。[官方权重配置](https://huggingface.co/google/owlv2-base-patch16-ensemble/blob/main/config.json) · [视觉结构](../detectors/owlvit_visual.py) · [补偿状态](../to_snn/ECMT/state.py) · [神经元状态](../to_snn/neurons/two_side.py)

QK 和 AV 的 `MatrixProductCompensation` 在首步各调用两遍同一矩阵乘，此后每步各调用五次（当前左右、两项旧状态交叉乘积、两项新状态交叉乘积）。T=8 时这两个模块每块共执行 74 次矩阵乘。普通 SDPA 只按当前 Q/K/V 返回 `softmax(scale·QKᵀ)V`。即使是首步，ECMT 还要在概率矩阵上执行带符号的阈值发放，后续步还依赖 QK、Softmax 和 AV 各自的历史。直接切回 ANN 的 Flash 分支会跳过这些更新。[矩阵补偿](../to_snn/ECMT/state.py) · [ECMT 位点](../detectors/owlvit_visual.py) · [PyTorch SDPA 定义](https://docs.pytorch.org/docs/2.12/generated/torch.nn.functional.scaled_dot_product_attention.html)

## 可借用的内核与候选实现

1. **先复用当前乘积。** 对纯矩阵乘，首步可共用同一次 GEMM 的结果。后续令 $L_t=\sum_{i=1}^t l_i$，$R_t=\sum_{i=1}^t r_i$，$P_t=L_t R_t/t$，返回 $P_t-P_{t-1}$，其中 $P_0=0$。将累计乘积展开，可得到现有代码中的当前项和两个交叉项。这种实数域重写每个模块每步只需一次新的 GEMM，T=8 时每块由 74 次减至 16 次。现有 GPU 稠密仿真的运行次数会减少。浮点运算顺序、阈值轨迹和按事件定义的 SOP 计数需分别验证。[当前递推](../to_snn/ECMT/state.py) · [SOP 统计口径](ANN_AND_SNN.md) · [浮点结合次序](https://github.com/pytorch/pytorch/blob/v2.1.2/docs/source/notes/numerical_accuracy.rst)
2. **融合一行上的 Softmax、差分和阈值选择。** 以 Triton 的 fused-softmax 为起点，对 3601 列补齐、屏蔽尾部，在行内做 FP32 最大值与指数和归约，得到归一化概率后做时间差分和 TwoSide 比较。这样可减少完整概率矩阵的中间读写。当前 TwoSide 已经在单个核内展开最多 8 档阈值并更新两个状态，本候选的增量是跨越前一个算子的边界。SpikingJelly 的多步 IF/LIF 内核及代码生成可借鉴在线程中沿时间推进、在不同神经元间并行的方法。其接口的单阈值 IF/LIF 需改写为这里的双侧多阈值与补偿规则。只在独立神经元输入历程可用时才能沿时间融合，整塔仍有跨层和跨步数据依赖。[Triton fused-softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html) · [已有 TwoSide 核](../to_snn/neurons/_two_side_triton.py) · [SpikingJelly 多步内核接口](https://spikingjelly.readthedocs.io/zh-cn/0.0.0.0.14/sub_module/spikingjelly.activation_based.neuron_kernel.html)
3. **按 FlashAttention 的办法分块读写，保留 ECMT 的概率历史。** 令 $Q_t,K_t,V_t$ 分别为每头发放 Q/K/V 的前缀和，$\alpha$ 为注意力缩放。实数域内，Softmax 补偿输出的前缀和是 $U_t=t\operatorname{softmax}(\alpha Q_t K_t^\top/t^2)$。若 $A_{t-1}$ 是已经发放的概率脉冲前缀和，膜电位等于累计输入减去累计发放，故当前充电后电位为 $U_t-A_{t-1}$。按原阈值选出一步脉冲并更新 $A_t$，再计算 $H_t=A_t V_t/t$，送出 $H_t-H_{t-1}$。每行第一遍按块取得完整归一化因子，第二遍重算对应的 QK 小块并执行阈值更新与 AV 累积。由于阈值函数不连续，提前用未归一的部分行值发放会改变结果。这种安排让每层跨步的大矩阵仅需保存 $A_t$，12 层合计约 6.96 GiB。代价包括重算 QK 和读写 $A_t$。这是从当前方程推导的定制核设计，A100 端到端速度取决于实际的 tile、带宽和寄存器压力。[FlashAttention 原论文](https://arxiv.org/abs/2205.14135) · [Triton 分块实现](https://github.com/triton-lang/triton/blob/v2.1.0/python/tutorials/06-fused-attention.py) · [作者神经元和矩阵递推](https://github.com/h-z-h-cell/Transformer-to-SNN-ECMT/blob/e449e919d645c3a0fe4b3008f0d9e1e3137315b7/trans_utils.py)

第三种推导做了小矩阵 CPU 核对。用 `torch.manual_seed(57)` 生成 FP64 标准正态 `[128,3,13,4]` 的 Q/K/V 序列，缩放 0.5，正负基础阈值均 0.0125，8 档，gap 2，单线程。在同一输入上对比现有 QK→Softmax→TwoSide→AV 和上述前缀公式。FP64 的 21,632 个概率脉冲全部一致，逐步 AV 输出的最大绝对差为 1.89 × 10⁻¹⁵。将同一序列转为 FP32 后，4 个脉冲不同，AV 最大绝对差为 0.00653。这里用 eager 张量运算验证方程，FP32 的阈值分歧说明需要在真实图像上检查每步误差和检测指标。[参与对照的算子](../to_snn/ECMT/state.py) · [参与对照的神经元](../to_snn/neurons/two_side.py)

同级 CLIP 仓库曾在 A100 上将 **RN50/DCGS** 的 MTH 神经元用 Triton 融合，记录了单神经元约 24–29 倍、B=256、T=16 的 RN50 视觉推理约 9.1 倍的加速。对应工作负载是卷积特征和四档阈值。这里的大矩阵属于 OWLv2 注意力，并且已经有单步 TwoSide 融合，评估新方案时应分别记录首步和后续步 GPU 时间、峰值 allocated 显存，以及包含检测头和指标计算的相同图片集墙钟耗时。若要判定瓶颈是显存带宽还是 Tensor Core 运算，可用 Nsight Compute 对照 DRAM 字节数和计算吞吐。Triton 2.1 的 `tl.dot` 默认 `allow_tf32=True`，自定义严格 FP32 对照需要显式设置。[同级 RN50 实测](../../SNN-feat-language/docs/SNN_PERFORMANCE.md) · [Nsight Compute 性能分析](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) · [Triton 2.1 的 tl.dot](https://github.com/triton-lang/triton/blob/v2.1.0/python/triton/language/core.py#L890-L908)
