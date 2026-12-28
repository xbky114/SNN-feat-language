# ANN 对照实验

| 方法 | `openai_vit_L_14` | `openai_rn50` |
| --- | --- | --- |
| Quantization | 从原始权重独立做各位宽的视觉伪量化 | 同左，含注意力池化 |
| Direct Early Exit | 第 1–24 个 block 的 CLS 复用原始 LayerNorm 和投影 | 不支持 |
| Ridge Early Exit | 第 1–24 个 block 的原始 CLS | 第 1–16 个 Bottleneck 的全局平均池化特征 |

Ridge 为每个出口独立拟合带偏置的线性层，目标是完整 ANN 在 L2 归一化前的图像向量。最后一个出口也参与拟合。详见[实验规格](../docs/BASELINES_SPEC.md)。

## 在 CUB 上共享一次划分

按[实验指南](../docs/USER.md#输入路径)准备 `FreeGrainLearning` 标注、`data/cub` 图片和 `data/metadata/cub_names.json`。在仓库根目录的同一个 Bash 会话中依次运行。示例仅用于跑通流程，可按需调整 `--device` 和批大小。

CUB 的 `val` 和 `test` 共用清单。先按细粒度类别分层留出 1% 用于评测，再从余下图片抽取最多 256 张拟合。每次拟合写出 `.pt` 参数文件和同名的 `.split.json` 清单，后者记录互斥的 `fit_ids` 和 `eval_ids`。第二次拟合直接复用第一次的清单。

```bash
conda activate llava
out=results/cub_baselines
common=(--dataset cub --data data/cub --device cuda --batch-size 8 --workers 0)
python -m baselines.ridge_early_exit.fit "${common[@]}" --clip openai_vit_L_14 \
  --holdout-fraction 0.01 --samples 256 --seed 42 --ridge-lambda 1.0 \
  --output "$out/openai_vit_L_14.pt"

shared=("${common[@]}" --manifest "$out/openai_vit_L_14.split.json")
python -m baselines.ridge_early_exit.fit "${shared[@]}" --clip openai_rn50 \
  --ridge-lambda 1.0 --output "$out/openai_rn50.pt"
```

若 `imnet` 或 `inat` 已备独立的训练清单和图片，首次拟合省略 `--holdout-fraction` 即可从 `train` 分层无放回抽样，使用完整 `val` 评测。`--samples` 默认上限为 8192 张，`--seed` 默认为 42。缺少独立训练集时须显式指定留出比例。

## 评测同一批图片

Ridge 从 `--heads` 读取划分，若另传 `--manifest` 则校验两者一致。其余入口省略 `--manifest` 会评测完整 `val`，在本例中会包含拟合图片。

以下命令默认使用普通提示词。比较[增强提示词](../docs/PROMPT.md)时，在评测前执行 `shared+=(--enriched-prompt)`，并将下面的 `plain` 换为 `enriched` 以保留两次结果。更换提示词无需重新拟合。

```bash
run="$out/plain"
for clip in openai_vit_L_14 openai_rn50
do
  python -m baselines.ridge_early_exit.eval "${shared[@]}" --clip "$clip" \
    --heads "$out/$clip.pt" --output-dir "$run/$clip/ridge"
  python -m baselines.quantization.eval "${shared[@]}" --clip "$clip" \
    --bits 4 8 --output-dir "$run/$clip/quant"
  python eval_ann.py "${shared[@]}" --clip "$clip" --output-dir "$run/$clip/ann"
done
python -m baselines.direct_early_exit.eval "${shared[@]}" --clip openai_vit_L_14 \
  --output-dir "$run/openai_vit_L_14/direct"
```

如已有[转换好的 RN50 DCGS 模型](../docs/USER.md#运行分类)，可在相同的留出集上评测 SNN。这里的 `--manifest` 只控制评测图片。要让 SNN 校准也避开留出集，转换时需给 `convert_clip` 传入独立的校准加载器。

```bash
python eval_snn.py "${shared[@]}" --clip openai_rn50 --snn weights/rn50_dcgs.pt \
  --coding rate_coding --T 8 --output-dir "$run/openai_rn50/snn"
```

## 读取结果

三个 `baselines.*.eval` 入口均在 `--output-dir` 写入 `config.json`（运行配置和划分）、`evaluation.log`（进度和汇总）及 `metrics.json`。原始 ANN 和 SNN 的输出格式见[实验指南](../docs/USER.md#查看产物)。

- `metrics.json` 的 `samples` 是每个点实际评测的图片数，应等于清单中 `eval_ids` 的长度。`results` 各行按 `axis` 指定的字段定位。量化的 `bits` 始终含原始浮点对照 `original`，省略 `--bits` 时另测 2、3、4、5、6、7、8、16 位。出口的 `block` 从 1 开始，ViT Direct 第 24 层可与原始 ANN 对照。
- 每行的 `accuracy`（层内准确率）和 `selectivity`（层级选择率）均以 `basic`、`subordinate`、`fine_grained` 为键。`semantic_depth` 是按图片平均的[语义深度](../docs/METRICS.md)。
- 单图 `flops_per_image = backbone_flops + head_flops`，只计到当前出口的主干和该出口的读出。各位宽计数相同。按[计数口径](../docs/FLOPS_AND_SOP.md)，RN50 原始 ANN 不计注意力池化，Ridge 计入新增线性层。
