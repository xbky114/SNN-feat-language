# CLIP 视觉编码器的四种 baseline

## 四种方法在做什么

**[ANN Quantization](#ann-quantization)**

量化 ANN 视觉编码器的所有权重。换不同的位宽，重复 forward，看语义如何变化。每个位宽都从原始权重开始。量化不会改变乘加数目，但会改变每次乘加的消耗，这部分留给后续数据分析。

**[Direct Early Exit](#direct-early-exit)**

对于 Transformer 结构的视觉编码器，直接拿出中间层的 CLS token，当作最后一层的 CLS token。后续流程不变，经过原来的 LayerNorm、投影和 L2 归一化，再与文本向量点乘，看语义如何随出口深度变化。

**[Ridge Early Exit](#ridge-early-exit)**

RN50 没有 CLS token。可以拿出中间层特征，做一个岭回归，每个出口只增加一个带偏置的线性层，预测完整 ANN 在最终归一化前的图像向量 $f$。这个方法也可以用于 ViT。ViT 取 CLS token，RN50 对特征图做全局平均池化。

推理时，中间层特征经过拟合好的线性层得到 $\hat f$，再做 $\hat f / \lVert \hat f \rVert_2$，与文本向量点乘，看语义如何变化。

**[EWS](#ews)**

把预训练 ANN 直接转换为具有局部递归连接的连续值 RNN。所有预训练参数保持冻结，每个时间步输入相同的图像，看语义如何随时间变化。

以 ViT 为例，原来的残差子层是 $x_l=x_{l-1}+F_l(x_{l-1})$。对 Attention 和 MLP 分支分别引入连续值隐藏状态，初始值 $h_l^0=0$。每步按下面的公式更新，记忆系数满足 $0<\alpha<1$。

$$
\begin{aligned}
h_l^t &= \alpha h_l^{t-1} + (1-\alpha)F_l(x_{l-1}^t) \\
x_l^t &= x_{l-1}^t + h_l^t
\end{aligned}
$$

### 如何读评测结果

评测完成后先打开对应目录的 **`metrics.json`**。`samples` 是每个实验点评测的图片数，`results` 中每条记录对应一个位宽、一个出口或一个时间步。

| 字段 | 含义 |
| --- | --- |
| `accuracy[k]` | 在第 $k$ 层的全部候选类别中，选对真实类别的图片比例 |
| `selectivity[k]` | 只比较一张图的三个真实标签，第 $k$ 层得分最高的图片比例 |
| `semantic_depth` | 三个真实标签的得分经 softmax 后，分别按 0、0.5、1 加权，再对图片取平均。越接近 1，越偏向细粒度描述 |
| `flops_per_image` | 每张图的视觉计算量，等于主干的 `backbone_flops` 加上输出层的 `head_flops` |

$k$ 从粗到细依次为 `basic`、`subordinate`、`fine_grained`。例如，查看第一个实验点的细粒度准确率，读 `results[0].accuracy.fine_grained`。

FLOPS 沿用 [eval_ann_flops 的口径](../docs/FLOPS_AND_SOP.md)，一次标量乘加计 1，跳过文本编码、图文点乘和 RN50 的注意力池化。原始 ANN 和 SNN 的独立运行方法见[实验指南](../docs/USER.md#运行分类)。

## ANN Quantization

**直接评测，无需拟合。** 先测原始 ANN，再依次测 2、4、8、16 位。每次都遍历完整验证集。这里做的是权重伪量化，即将权重映射到离散值后用原浮点类型执行 forward。激活值和文本编码器保持不变。

```bash
args=(
  --clip openai_vit_L_14                       # 量化 ViT-L/14，也支持 openai_rn50
  --dataset imnet                              # 使用 ImageNet-3L 验证集
  --data data/imagenet                         # 图片根目录，下面有 val/
  --device cuda                                # 在 GPU 上推理，使用 CPU 时改为 cpu
  --batch-size 8                               # 每批处理 8 张图片
  --workers 0                                  # 在主进程加载图片
  --bits 2 4 8 16                              # 每个位宽单独跑一遍，取 2 到 32 之间互不重复的整数
  # --enriched-prompt                          # 可选，启用增强提示词
  --output-dir results/imnet/vit_l14/quant     # 保存本次量化评测的目录
)
python -m baselines.quantization.eval "${args[@]}"  # 运行原始 ANN 和各位宽的评测
```

**产物保存在 `results/imnet/vit_l14/quant/`。**

| 文件 | 内容 |
| --- | --- |
| `metrics.json` | 5 条结果，`bits` 依次为 `"original"`、2、4、8、16。对照各位宽的三项语义指标，单图 FLOPS 相同 |
| `config.json` | 模型、数据、提示词、各位宽的整数范围、量化范围和缩放规则 |
| `evaluation.log` | 每个位宽的评测进度、已处理图片数和最终指标 |

程序只在评测期间修改权重，不保存量化模型。省略 `--bits` 时，除原始 ANN 外默认测 2、3、4、5、6、7、8、16 位。

## Direct Early Exit

**直接评测，仅支持 ViT-L/14。** 每个完整 block 后设一个出口，共 24 个。Attention 和 MLP 不分开设出口。一次 forward 收集所有出口的 CLS token，无需逐层运行命令。

```bash
args=(
  --clip openai_vit_L_14                       # 使用 ViT-L/14 的原始 LayerNorm 和投影
  --dataset imnet                              # 使用 ImageNet-3L 验证集
  --data data/imagenet                         # 图片根目录，下面有 val/
  --device cuda                                # 在 GPU 上推理，使用 CPU 时改为 cpu
  --batch-size 8                               # 每批处理 8 张图片
  --workers 0                                  # 在主进程加载图片
  # --enriched-prompt                          # 可选，启用增强提示词
  --output-dir results/imnet/vit_l14/direct    # 保存全部 24 个出口的评测结果
)
python -m baselines.direct_early_exit.eval "${args[@]}"  # 评测每个 block 后的 CLS token
```

**产物保存在 `results/imnet/vit_l14/direct/`。**

| 文件 | 内容 |
| --- | --- |
| `metrics.json` | 24 条结果，`block` 从 1 到 24。每条记录在该出口退出时的单图 FLOPS 和三项语义指标 |
| `config.json` | 模型、输入分辨率、数据集、提示词和评测参数 |
| `evaluation.log` | 评测进度、已处理图片数和各出口的最终指标 |

例如，`block=6` 的 FLOPS 只算到第 6 个 block，再加一次原始输出投影。第 24 个出口走完整 ANN 的读出流程，可与量化实验中的 `"original"` 对照。

## Ridge Early Exit

**先拟合，再评测。** 每个完整 block 后设一个出口。ViT-L/14 有 24 个出口，RN50 有 16 个出口。最后一个出口也要拟合。两个步骤的 `--clip`、`--dataset` 和参数文件必须对应。

### 从训练集抽样拟合 Ridge

只从训练集按细粒度类别分层、无放回抽样。所有出口共用这批图片。标签只用于抽样，回归目标来自完整 ANN。拟合时还会读取评测清单，检查训练样本与评测图片没有重叠。

```bash
args=(
  --clip openai_vit_L_14                         # 冻结 ViT-L/14，提取中间特征和最终图像向量
  --dataset imnet                                # 从 ImageNet-3L 训练集抽样
  --data data/imagenet                           # 图片根目录，下面有 train/ 和 val/
  --device cuda                                  # 在 GPU 上拟合，使用 CPU 时改为 cpu
  --batch-size 8                                 # 每批提取 8 张图片的特征
  --workers 0                                    # 在主进程加载图片
  --samples 8192                                 # 训练集抽样上限，默认 8192 张
  --seed 42                                      # 训练集抽样的随机种子，默认值为 42
  --ridge-lambda 1.0                             # 岭回归正则化系数，须大于 0，只惩罚权重
  --output results/imnet/vit_l14/ridge/heads.pt  # 保存所有出口的参数文件，下一步会读取
)
python -m baselines.ridge_early_exit.fit "${args[@]}"  # 一次拟合所有出口的线性层
```

**拟合产物保存在 `results/imnet/vit_l14/ridge/`。**

| 文件 | 内容 |
| --- | --- |
| `heads.pt` | 每个出口的权重和偏置，以及模型信息、实际拟合样本数、正则化系数和样本清单。下一步将它传给 `--heads` |
| `heads.split.json` | 可直接查看的样本清单。`fit_ids` 是抽到的 8,192 张训练图，`eval_ids` 是全部 25,250 张验证图。另记录随机种子和抽样上限 |

这一步只拟合参数，尚未计算语义指标和 FLOPS。

- 训练集小于抽样上限时使用全部训练图。例如 CUB 默认用 5,994 张训练图拟合，保留全部 5,794 张测试图评测。缺少训练数据时拟合会报错。iNat21-F 需按 [FreeGrainLearning 说明](../FreeGrainLearning/README.md) 另备 `inat21-F-train.txt` 和训练图片。


### 用拟合好的线性层评测

拟合成功后运行下面的命令。评测读取 `heads.pt` 中的样本清单，核对完整验证集或测试集，无需加载训练图片。只更换提示词时，可直接复用拟合好的参数。

```bash
args=(
  --clip openai_vit_L_14                         # 使用与拟合时相同的视觉编码器
  --dataset imnet                                # 使用 ImageNet-3L 完整验证集
  --data data/imagenet                           # 图片根目录，评测读取 val/
  --device cuda                                  # 在 GPU 上推理，使用 CPU 时改为 cpu
  --batch-size 8                                 # 每批处理 8 张图片
  --workers 0                                    # 在主进程加载图片
  --heads results/imnet/vit_l14/ridge/heads.pt   # 读取上一步拟合的全部出口参数
  # --enriched-prompt                            # 可选，启用增强提示词
  --output-dir results/imnet/vit_l14/ridge/eval  # 保存本次评测的目录
)
python -m baselines.ridge_early_exit.eval "${args[@]}"  # 评测每个出口预测的图像向量
```

**评测产物保存在 `results/imnet/vit_l14/ridge/eval/`。**

| 文件 | 内容 |
| --- | --- |
| `metrics.json` | 按 `block` 列出每个出口的三项语义指标和单图 FLOPS。ViT-L/14 有 24 条，RN50 有 16 条 |
| `config.json` | 参数文件路径、实际拟合张数 `fit_samples`、正则化系数、样本清单和评测设置 |
| `evaluation.log` | 评测进度、已处理图片数和各出口的最终指标 |

例如，`block=6` 的 FLOPS 只算到第 6 个 block，再加第 6 个出口的线性层。拟合成本和前五个出口的线性层都不计入这次退出的推理成本。

## EWS

**直接评测，无需拟合或校准。** 每批图片从零状态开始。ViT-L/14 的 24 个 block 各有 Attention 和 MLP 两份状态，共 48 份。RN50 在每个 Bottleneck 的最后一个 BN 输出处做平滑，共 16 份。每一步都用当步的最终图像向量打分，跨步保留的是隐藏状态。

```bash
args=(
  --clip openai_vit_L_14                         # 将预训练 ViT-L/14 转换为 RNN，也支持 openai_rn50
  --dataset imnet                                # 使用 ImageNet-3L 验证集
  --data data/imagenet                           # 图片根目录，下面有 val/
  --device cuda                                  # 在 GPU 上推理，使用 CPU 时改为 cpu
  --batch-size 8                                 # 每批处理 8 张图片，显存不足时减小
  --workers 0                                    # 在主进程加载图片
  --alpha 0.9                                    # 记忆系数，保留 90% 旧状态，加入 10% 当前分支输出
  --T 8                                          # 同一批图片重复输入 8 步，每一步都评测
  # --enriched-prompt                            # 可选，启用增强提示词
  --output-dir results/imnet/vit_l14/ews_a09_t8  # 保存本次 8 步评测的目录
)
python -m baselines.EWS.eval "${args[@]}"  # 按时间步评测，模块名 EWS 为大写
```

**产物保存在 `results/imnet/vit_l14/ews_a09_t8/`。**

| 文件 | 内容 |
| --- | --- |
| `metrics.json` | 8 条结果，`timestep` 从 1 到 8。每步记录三项语义指标、当步单图 FLOPS 和累计单图 FLOPS |
| `config.json` | 记忆系数 `alpha`、步数 `T`、隐藏状态精度 `state_dtype`、分支数 `residual_branches` 和评测设置 |
| `evaluation.log` | 按批记录的评测进度、已处理图片数和各时间步的最终指标 |

比较运行到第 $t$ 步的总开销时，读 **`cumulative_flops_per_image`**。每步执行一次完整视觉前向，按当前口径不计逐元素平滑更新，因此 `flops_per_image` 等于一次原始 ANN 的单图 FLOPS，第 8 步的累计值是它的 8 倍。

EWS 参考 [Parallel Cascaded Networks](https://proceedings.neurips.cc/paper/2021/file/e894d787e2fd6c133af47140aa156f00-Paper.pdf) 的 Exponentially Weighted Smoothing。[作者实现](https://github.com/michael-iuzzolino/CascadedNets/blob/2746320395424697d7225e9042e5b0fa8657345e/models/tdl.py#L29-L62) 对应 `baselines/CascadedNets` 子模块，运行上述命令无需初始化它。
