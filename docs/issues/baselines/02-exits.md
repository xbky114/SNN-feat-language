# 02 完整 block 特征、FLOPS 与 Direct

Status: resolved

按[实验规格](../../BASELINES_SPEC.md)第 3、5–7 节实现 `BlockFeatureExtractor`、`count_full_flops`、`count_exit_flops` 及 Direct 入口，接入 [01 公共评测](01-evaluation.md)。

## 验收

- 每批一次前向返回 ViT 的 24 个原始 CLS 或 RN50 的 16 个池化向量，拟合时同时返回未归一化的原始图像向量。抽查首尾与阶段交界处的截断前向。
- Direct 仅支持 ViT-L/14，复用原始读出。第 24 层向量、分数和指标与 ANN 一致，FLOPS 与原计数完全相等。
- 逐出口只计主干前缀与当前读出。RN50 第 16 层主干计数等于原 ANN，Ridge 另计线性层。

## Comments

`9a3cba7` 实现逐层特征提取、单图 FLOPS 统计与 Direct，`efc8b35` 加强模型校验。ViT-L/14 的 24 个出口和 RN50 的 16 个出口逐一通过截断前向计数核对，Direct 末层的向量、分数和指标与 ANN 一致。
