# OWL-ViT 的 ANN 与 ECMT 实验

`ovd` 分支用同一组检测头和同一套评测器比较 ANN 与逐步读出的 SNN。模型工厂加载检测器适配器。适配器提供图像预处理、稠密视觉 backbone、转换计划、文本编码及检测头。ECMT 只接收视觉 backbone，生成的产物可以独立保存、重置和加载。完整协议见 [OVD_SPEC](OVD_SPEC.md)。

## 环境与模型

在仓库根目录运行以下命令。下载模型时沿用当前 shell 的 Hugging Face 登录和 mirror 配置。

```bash
conda activate llava
git submodule update --init shine scenic Transformer-to-SNN-ECMT
python -m pip install -r requirements-ovd.txt
```

检测器使用 OWLv2。

`--detector` 沿用 `owlvit-base-patch16`（默认）和 `owlvit-large-patch14`，分别加载 Google 的 OWLv2 B/16 和 L/14 ensemble 权重。原 B/32 选项缺少对应的官方 v2 权重，已移除。图像在右侧或底部补灰成正方形后缩放至 960 × 960 或 1008 × 1008。切换到 v2 后，已有 v1 视觉 SNN 产物需用相应数据集重新校准。

`eval_ann.py` 和 `get_snn.py` 默认使用 `--precision auto`。支持 Flash Attention 的 CUDA 设备用 FP16 ANN 做评测或校准，其他设备使用 FP32。`--precision fp16` 显式要求 FP16 Flash Attention，`--precision fp32` 选择 FP32 基线。

由 FP16 ANN 转换的 SNN 将视觉权重以 FP16 保存和加载，输入像素舍入至 FP16。卷积、线性投影和归一化在使用时将权重升为 FP32。ECMT 通过显式 QK/AV、原生 softmax 和 FP32 阈值判定推进时间，CUDA 上按 `fused` 配置融合状态更新。评测按层执行全部时间步并释放该层状态，读出在 FP32 累计，然后送入配套的检测头。旧的 FP32 产物继续按原方式加载。A100 上的 ViT-B/16、T=64 可用 `--batch-size 2`。

## 运行

以下命令假设已按[数据说明](DATASETS.md)解包两个数据集，并分别准备好校准图像目录。两个转换产物从同一份 ANN 检测权重独立校准。示例逐步评测到 T=8，使用率编码。稠密注意力需要较多显存，默认 batch size 为 1。

```bash
detector=owlvit-base-patch16
for dataset in fsod inatloc; do
    python get_snn.py --dataset "$dataset" --calibration-dir "data/calibration/$dataset" \
        --detector "$detector" --params to_snn/conversion_param_templates/ECMT.yaml \
        --output "weights/${dataset}_${detector}_ecmt.pt" --device cuda
    python eval_ann.py --dataset "$dataset" --data "data/$dataset" \
        --detector "$detector" --prompts basic shine children \
        --output-dir "results/$dataset/$detector/ann" --device cuda
    python eval_snn.py --dataset "$dataset" --data "data/$dataset" \
        --detector "$detector" --snn "weights/${dataset}_${detector}_ecmt.pt" --T 8 --coding rate_coding \
        --prompts basic shine children --output-dir "results/$dataset/$detector/ecmt" --device cuda
done
```

转换会写出视觉产物和同名 JSON 校准报告。SNN 评测按型号加载配套的 ANN 检测头与文本权重。转换时将 ANN 各张量的名称、形状、数据类型和内容，以及模型配置、词表、BPE 合并规则和文本上下文长度纳入 SHA-256 摘要。加载时会校验该摘要，允许使用内容相同的副本。缺少摘要的早期产物需重新转换。每个实验目录中的 `metrics.json` 记录[指标](METRICS.md)，SNN 的 `per_timestep` 按 1 到 T 排列，`final` 对应最后一步。

ANN 和 SNN 默认执行全部三种策略，也可以用 `--prompts basic shine` 选取子集。多个策略共用每批图像、每个时间步的视觉特征，各自输出 `<output-dir>/<prompt>/metrics.json` 和 `evaluation.log`。只选一种策略时，两个文件直接写在 `<output-dir>` 下。日志包含运行参数、首批及每隔 `--print-interval` 个批次（默认 20）的累计样本数和检测框匹配统计，以及最终指标。SNN 的进度取第 T 步，完整的逐步结果在 `metrics.json`。

单机多卡 SNN 评测使用 `--devices 0 2` 指定可见 CUDA 设备编号。`--batch-size` 和 `--workers` 均按每张卡设置。各卡轮流领取完整批次，每张图执行全部 T 步，各自的进度写入对应 prompt 目录下的 `evaluation.gpu<ID>.log`。主进程在输出目录内临时存储逐图匹配记录，合并后统一计算全数据集的逐步指标。设置了 `CUDA_VISIBLE_DEVICES=0,2` 时，对应的参数为 `--devices 0 1`。

## 视觉 backbone 的 FLOPs 和 SOP

从输入的 patch 投影算到 `DenseVision` 返回全部视觉 token。ANN 的 FLOPs 栏直接填单张图的标量乘加次数。SNN 每步把首层 patch 投影记为稠密 FLOPs；之后的固定权重投影按非零输入触发的连接数记 SOP，attention 矩阵乘法按两侧都非零的标量乘积数记 SOP。ECMT 时间补偿纳入计算，同一次补偿中可复用的相同乘积只记一次。归一化、激活、残差加法和神经元状态更新均跳过。检测头、文本查询和评测指标在统计范围之外。

在 `ovd` 工作树根目录运行。ANN FLOPs 默认将运行日志 `flops.log` 和结果 `flops.json` 写入 `results/<detector>_ann`，可用 `--output-dir` 指定目录。

```bash
python eval_ann_flops.py --detector owlvit-base-patch16
python eval_snn_sop.py --dataset fsod --data data/fsod --detector owlvit-base-patch16 \
    --snn weights/fsod_owlvit-base-patch16_ecmt.pt --T 8 --n-sop 512 \
    --output-dir results/fsod/owlvit-base-patch16/ecmt
```

SOP 使用所选检测器的正式预处理和该数据集的校准产物。评测与校准 dataloader 默认按种子 0 无放回打乱，也可在构造时指定 `seed` 或 `shuffle=False`。SOP 默认抽取 512 张图，数据集较小时使用实际图片数。输出目录中的 `sop.log` 记录进度，`sop.json` 的 `sop_samples` 记录实际样本数，`per_timestep` 每行记录该步新增的 `flops_per_image` 和 `sop_per_image` 均值。

## 官方权重数值核对

在 128 × 96 的非方形图像上，正式 OWLv2 B/16 ensemble 权重与 Hugging Face 原生模型的全部 3,600 个预测框和区域嵌入一致，分类 logits 的最大绝对误差为 7.63 × 10⁻⁶。

### OWL-ViT v1 历史结果

以下结果来自旧版 OWL-ViT B/16。实验使用 v1 的 Google HF 权重，将同一套权重张量映射回 Flax 布局，在固定版本的 Scenic 原生模型上执行前向。输入是回归测试中的 128 × 96 RGB 图，查询是 `a bird`、`a cat` 和 `a tree`。比较全部 2,304 个 patch 的结果如下。框误差单位为原图像素，嵌入和 logits 为逐元素绝对误差。

| 输出 | 平均绝对误差 | 最大绝对误差 |
|---|---:|---:|
| 原图框角坐标 | 0.0000619 | 0.003922 |
| 区域嵌入 | 1.187 × 10⁻⁷ | 8.397 × 10⁻⁶ |
| 类别 logits | 3.153 × 10⁻⁵ | 7.229 × 10⁻⁴ |

Scenic 源码版本为 `77d19427`，JAX 和 Flax 分别为 0.4.33 和 0.10.0。两端权重均来自同一份 Google HF 检测检查点。
