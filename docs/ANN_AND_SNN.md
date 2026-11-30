# OWL-ViT 的 ANN 与 ECMT 实验

`ovd` 分支用同一组检测头和同一套评测器比较 ANN 与逐步读出的 SNN。模型工厂加载检测器适配器。适配器提供图像预处理、稠密视觉 backbone、转换计划、文本编码及检测头。ECMT 只接收视觉 backbone，生成的产物可以独立保存、重置和加载。完整协议见 [OVD_SPEC](OVD_SPEC.md)。

## 环境与模型

在仓库根目录运行以下命令。下载模型时沿用当前 shell 的 Hugging Face 登录和 mirror 配置。

```bash
conda activate llava
git submodule update --init shine scenic Transformer-to-SNN-ECMT
python -m pip install -r requirements-ovd.txt
hf download google/owlvit-base-patch16 --revision 4b420debb9c806fc4caf9ecc8efb72208c0db892 --local-dir weights/owlvit-base-patch16
```

## 运行

以下命令假设已按[数据说明](DATASETS.md)解包两个数据集，并分别准备好校准图像目录。两个转换产物从同一份 ANN 检测权重独立校准。示例逐步评测到 T=8，使用率编码。稠密注意力需要较多显存，默认 batch size 为 1。

```bash
for dataset in fsod inatloc; do
    python get_snn.py --dataset "$dataset" --calibration-dir "data/calibration/$dataset" \
        --checkpoint weights/owlvit-base-patch16 --params to_snn/conversion_param_templates/ECMT.yaml \
        --output "weights/${dataset}_ecmt.pt" --device cuda
    for prompt in basic shine children; do
        python eval_ann.py --dataset "$dataset" --data "data/$dataset" \
            --checkpoint weights/owlvit-base-patch16 --prompt "$prompt" \
            --output-dir "results/$dataset/ann/$prompt" --device cuda
        python eval_snn.py --dataset "$dataset" --data "data/$dataset" \
            --snn "weights/${dataset}_ecmt.pt" --T 8 --coding rate_coding --prompt "$prompt" \
            --output-dir "results/$dataset/ecmt/$prompt" --device cuda
    done
done
```

转换会写出视觉产物和同名 JSON 校准报告。SNN 评测默认从产物记录的位置加载配套的 ANN 检测头与文本权重；移动权重后可显式传入 `--checkpoint`。转换时将 ANN 各张量的名称、形状、数据类型和内容，以及模型配置、词表、BPE 合并规则和文本上下文长度纳入 SHA-256 摘要。加载时会校验该摘要，允许使用内容相同的副本。缺少摘要的早期产物需重新转换。每个实验目录中的 `metrics.json` 记录[指标](METRICS.md)，SNN 的 `per_timestep` 按 1 到 T 排列，`final` 对应最后一步。

## 官方权重数值核对

使用上例的 Google HF 权重，将同一套权重张量映射回 Flax 布局，在固定版本的 Scenic 原生模型上执行前向。输入是回归测试中的 128 × 96 RGB 图，查询是 `a bird`、`a cat` 和 `a tree`。比较全部 2,304 个 patch 的结果如下。框误差单位为原图像素，嵌入和 logits 为逐元素绝对误差。

| 输出 | 平均绝对误差 | 最大绝对误差 |
|---|---:|---:|
| 原图框角坐标 | 0.0000619 | 0.003922 |
| 区域嵌入 | 1.187 × 10⁻⁷ | 8.397 × 10⁻⁶ |
| 类别 logits | 3.153 × 10⁻⁵ | 7.229 × 10⁻⁴ |

Scenic 源码版本为 `77d19427`，JAX 和 Flax 分别为 0.4.33 和 0.10.0。两端权重均来自同一份 Google HF 检测检查点。仓库中保留一个 patch 的 Scenic 参考输出用于回归测试。设置 `OVD_B16_CHECKPOINT` 后运行 `python -m pytest -q tests` 可同时验证该参考输出与轻量测试。
