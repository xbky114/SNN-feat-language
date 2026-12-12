# 从图像和标签到逐步指标

```mermaid
flowchart TD
    D["图像、标注与类别名称"] -->|按清单组装| L["dataloader.py"]
    L -->|类别名与父子关系| P["prompt.py"]
    P -->|提示词| E["CLIP 文本编码器"]
    L -->|图像| A["ANN 视觉编码器"]
    L -->|校准图像| C["get_snn.py"]
    W["CLIPAdapter"] -->|视觉模块与转换计划| C
    Y["YAML"] -->|转换参数| C
    C -->|保存| V["SNNArtifact"]
    S["SpikeCLIP 视觉权重"] -->|单独封装| V
    V -->|加载| B["CLIPWithSNNVisual"]
    L -->|同一批图像重复输入| B
    A -->|单次图像向量| M["eval_ann.py 或 eval_snn.py"]
    B -->|逐步图像向量| M
    E -->|各层类别向量| M
    L -->|三个真实标签| M
    M -->|按样本汇总| R["各自目录下的 metrics.json"]
```

ANN 和 SNN 分开评测。已有匹配的视觉模型文件时，SNN 评测从加载 `SNNArtifact` 开始，跳过校准。

## 一张图如何对应三个标签

[`dataloader.py`](../dataloader.py) 从 `FreeGrainLearning/data/` 读取清单。每行的相对路径用于定位图片，后三列 ID 依次对应 `basic`、`subordinate`、`fine_grained`。`HierarchyDataLoader` 按 ID 排列各层的 `class_names`，再把样本的 ID 换成名称。子类在同一层有多个父类时，加载器会报错。

| 数据集 | 默认清单 | 类别名与父子关系 |
| --- | --- | --- |
| `imnet` | `imagenet-F-val.txt` | 三份 `imagenet-3L-id_*_dic.json` 提供名称，`imagenet-3L-tree.json` 提供层级 |
| `inat` | `inat21-F-val.txt` | 从目录名解析分类信息，与 `inat21_names.json` 的 ID 和名称核对。父子关系来自标注 |
| `cub` | `cub-Real-val.txt` | 从 `cub_names.json` 取目和科，从类别目录取物种名。父子关系来自标注 |

图片转为 RGB 后，`clip_preprocess` 用双三次插值缩放、居中裁剪，再转为张量并按 CLIP 的均值和标准差归一化。每批有一份 `[B, 3, H, H]` 图像张量和三列长度为 B 的标签。转换时 H 固定为 224，分类取后端输入分辨率，统计 SOP 时由 `--image-size` 指定。加载器默认以种子 0 打乱样本，保留最后一个不足整批的批次。

## 校准如何改变视觉模型

[`get_snn.py`](../get_snn.py) 将 YAML 参数、视觉模块的替换计划和校准加载器交给转换方法。校准只用图像。转换和分类默认都读 `val` 清单，指定同一数据集时，两者会用到相同图片。

- **DCGS** 的 `var` 模式汇总 ReLU 输入的均值和方差。`max` 和百分位模式取 ReLU 输出，先逐批计算，再按各批图片数加权平均。因此改变批大小可能改变阈值。
- **MMSE** 第一遍找出各层 ReLU 输入的最大值，第二遍比较候选阈值下的编码输出与原始 ReLU 输出。每层选取均方误差最小的候选值。
- **ECMT** 对激活值采样，用上下分位数估计正负阈值，在注意力和前馈网络中插入双向神经元。Softmax 后用固定阈值。ViT-L/14 的 `mlp.c_proj_neuron` 另用 0.25 和 0.08 作为正负阈值。

转换器把视觉模型封装为 `SNNArtifact`。SpikeCLIP 则直接封装已微调的视觉权重。两条路径都在分类时另载匹配的 CLIP 文本编码器。

## 时间维在哪里产生

[`prompt.py`](../prompt.py) 默认给每类生成一句 `a photo of {text}`。使用[增强提示词](PROMPT.md)时，每个直接子类贡献一句描述，叶节点只描述自身。各句的向量先归一化，按类求均值后再归一化。ANN 总是在遍历图片前编码文本。SNN 启用增强提示词时也会预先编码，默认则每批按层编码一次，供所有时间步共用。

ANN 为一批图像输出形状为 `[B, D]` 的特征，D 是图像向量的维度。SNN 的 [`CLIPWithSNNVisual.encode_image`](../clip_with_snn_visual.py) 在每批开始时重置状态，连续 T 次输入同一批图像。设第 t 次视觉输出为 x(t)，第一步取 c(1) = x(1)，此后按[时间编码](../to_snn/coding.py)更新。

| 编码 | 截至第 t 步的特征 |
| --- | --- |
| `rate_coding` | 前 t 步均值，`c(t) = c(t-1) + (x(t) - c(t-1)) / t` |
| `differential_coding` | 按步号倒数加权累加，`c(t) = c(t-1) + x(t) / t` |

RN50 的 c(t) 是特征图，每步还要经过原 ANN 的注意力池化。ViT 和 SpikeCLIP 直接给出投影向量。包装器把各步向量堆成 `[T, B, D]`，三个层级共用同一组图像特征。

## 从指标反查得分

[`eval_ann.py`](../eval_ann.py) 和 [`eval_snn.py`](../eval_snn.py) 将归一化后的图文向量做点积，再乘以 `exp(logit_scale)`。某层有 C 个类别时，ANN 得分形状为 `[B, C]`，SNN 为 `[T, B, C]`。标签名称通过该层类别表映射到真实类别所在列。

| 字段 | 单张图片如何计入 |
| --- | --- |
| `accuracy` | 在每层全部 C 列中取最高分，选中真实类别记 1 |
| `selectivity` | 取三个真实类别的得分，最高分所在层记 1，并列时取靠前的层 |
| `semantic_depth` | 对这三个得分做 softmax，再按从粗到细的权重 0、0.5、1 求加权和 |

各项按实际样本数平均。SNN 逐步汇总到 `per_timestep`，并将末项复制到 `final`。逐图得分只在内存中，无法从汇总文件还原某张图的预测。

## 运算量单独统计

[`eval_ann_flops.py`](../eval_ann_flops.py) 用一张全零图统计 `adapter.visual` 的稠密乘加次数。[`eval_snn_sop.py`](../eval_snn_sop.py) 从打乱的清单取图，最后一批只取剩余配额。`SNNOpsCounter` 按步累计视觉运算量，再除以实际图片数。两者都不读取分类结果，也不计 RN50 的外置注意力池化。

[产物查看](USER.md#查看产物) · [运算量口径](FLOPS_AND_SOP.md) · [代码结构](ANN_AND_SNN.md)
