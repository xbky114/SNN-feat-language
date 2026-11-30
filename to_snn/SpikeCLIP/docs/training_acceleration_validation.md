# 训练加速验收记录

日期：2026-11-14。环境为现有 spikeclip；未下载依赖、模型或数据。原数据未修改。

## 数据与缓存

按用户最终要求，已删除 `/newdata/SpikeCLIP/data` 下全部复制的原始数据（删除时约100GiB），保留原始数据和SSD上的缓存。不再要求先复制数据集。

- ImageNet直接从 `/data/home/bky/SpikeCLIP/data` 指向的原数据生成，2026-11-14 17:59:35完成；缓存目录 `/newdata/SpikeCLIP/cache/imnet`，训练1,281,167、验证50,000、1,000类，约19.10GB（17.79GiB）。
- CUB缓存目录 `/newdata/SpikeCLIP/cache/cub`，训练5,994、验证5,794、200个物种常用名，约169.5MB（161.7MiB）。
- 两个缓存目录均位于SSD `/newdata`，ready manifest已发布。CUB缓存没有因清理原图副本而重建或删除。
- 生成过程中将ImageNet读取worker从8调为16，使用已提交的样本进度续作，未从头重算；原始数据未修改。

缓存 `inputs.npy` 保存FP32的32×32学生输入，`features.npy` 保存FP32教师输出。默认使用在线训练相同的AMP教师计算，训练读取时恢复其FP16计算dtype；存储dtype与计算dtype不同。文本标签、类别顺序、实际教师权重hash、预处理和精度配置写入manifest。完整缓存才发布manifest；未完成拒绝训练，同命令可继续已提交的样本位置。

CUB生成完成后重复执行生成命令返回 `Cache already complete`，没有重复计算；改用原始数据路径复查也通过。

## 测试

- 最终完整缓存校验通过：两个数据集的训练/验证数量、类别数、FP32数组、标签范围、文本标签校验和及教师配置/权重指纹均正确。每个split抽查首/中/末样本，共12个：FP32学生输入与原图重新预处理逐bit一致；教师特征与单样本AMP复算的余弦相似度均大于0.999999，最大绝对差0.00390625（生成与复算batch形状不同）。原始SSD复制目录确认不存在。

- 全部CPU测试：`52 passed, 16 skipped`，跳过项为GPU测试。
- 神经元与视觉模型GPU测试：`17 passed`，包括CPU测试重叠项；覆盖FP16/FP32、真实shape、阈值邻域、state/reset、两次autograd.grad、预训练和两种微调。
- 缓存CPU/GPU测试：`11 passed`，包括CPU测试重叠项；AMP下缓存和在线loss及参数梯度一致，覆盖预训练、CE+KL和角度gating。
- 双A100组合测试通过：Triton、SyncBN、AMP、在线和缓存训练、三种loss分支、非均匀验证分片且精确计数。
- 实际CUB数据完整一轮微调和验证通过：5994训练样本（batch128，47批），5794验证样本，生成checkpoint和train.log。此项从固定随机初始化学生启动，只验证流程，不作为训练精度结论。
- 同一真实CUB数据、同一随机初始checkpoint、单卡batch128的直接SSD原图 + Torch对照也跑完一轮：训练循环44.5秒；缓存 + Triton为10.1秒，单次对照节省77.3%。两次均验证5794样本并保存checkpoint；包括各自启动/末批shape开销，未重复测量，不外推为ImageNet收益或最终精度等价。
- `bash -n` 和 `git diff --check` 通过。

## 性能与适用范围

神经元融合的默认完整模型B64计算基准从0.1931秒降至0.0962秒/step（节时50.2%），不含I/O；详细方法和数值误差见 [神经元实现记录](neuron_acceleration_results.md)。没有把该结果宣称为完整ImageNet epoch收益。

训练默认 `--neuron_backend auto`，支持的CUDA节点使用Triton，CPU回退Torch；显式 `--neuron_backend torch` 可对照。语言分支、T8、checkpoint格式、SyncBN和loss保持原行为。当前融合backward仅支持一阶梯度，二阶梯度需使用Torch路径。

缓存训练通过 `CACHE_DIR=/newdata/SpikeCLIP/cache/imnet` 或 `.../cub` 传给bash脚本。README默认流程已使用缓存；如需直接读取原图，须清空CACHE_DIR并显式设置 `DATA_DIR=/data/home/bky/SpikeCLIP/data`，因为SSD上的原图副本已删除。生成与运行命令见仓库README。
