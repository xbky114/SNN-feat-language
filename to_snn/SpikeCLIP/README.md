# SpikeCLIP 训练操作

训练分两步：**先用 ImageNet 预训练，再用预训练得到的模型微调。**
微调数据集可以选择 ImageNet 或 CUB。

## 1. 进入环境

每次打开终端后，先执行：

```bash
conda activate spikeclip
cd /data/home/bky/SpikeCLIP
export CACHE_DIR=/newdata/SpikeCLIP/cache/imnet
```

训练直接读取 SSD 上的缓存，不需要复制原始数据集：

- ImageNet：`/newdata/SpikeCLIP/cache/imnet`
- CUB：`/newdata/SpikeCLIP/cache/cub`

上面的 `CACHE_DIR` 默认选择 ImageNet；下面的 CUB 命令会单独选择 CUB 缓存。

## 2. 预训练

默认使用一张 GPU，在 ImageNet 上训练 200 轮：

```bash
bash vision/alignment_ft/bash/alignment.sh
```

启动后，终端会打印本次模型的保存目录，例如：

```text
Checkpoints: output/imnet/alignment/20261114-100000
```

预训练保存最新模型 `last.pth.tar` 和最佳模型 `model_best.pth.tar`，不再生成 `checkpoint-数字.pth.tar`。微调使用 `model_best.pth.tar`。

## 3. 填写预训练模型路径

把下面的时间目录换成你实际运行产生的目录：

```bash
export VISION_PATH="$PWD/output/imnet/alignment/20261114-100000/model_best.pth.tar"
```

检查路径是否正确：

```bash
ls "$VISION_PATH"
```

如果提示文件不存在，请先改正路径，再执行微调。

## 4. 微调：选择一个数据集

微调每 100 轮为一个区间，保留该区间验证指标最好的模型：`best-epoch-1-100.pth.tar`、`best-epoch-101-200.pth.tar`、`best-epoch-201-300.pth.tar`、`best-epoch-301-400.pth.tar`。每个区间内只在指标改善时更新对应文件，进入下一区间后保留前一区间的最佳模型；`last` 和全局 `model_best` 仍独立保存。

### 用 CUB 微调

```bash
CACHE_DIR=/newdata/SpikeCLIP/cache/cub bash vision/alignment_ft/bash/dual_ft.sh --dataset cub
```

训练 400 轮，使用 200 个鸟类物种的常用名作为文本标签。
最佳模型保存在：

```text
output/cub/finetune/本次时间目录/model_best.pth.tar
```

### 用 ImageNet 微调

```bash
bash vision/alignment_ft/bash/dual_ft.sh --dataset imnet
```

训练 400 轮，最佳模型保存在：

```text
output/imnet/finetune/本次时间目录/model_best.pth.tar
```

## 使用加速和缓存

CUDA 训练默认自动使用 Triton 神经元加速。需要切回原实现时，在命令末尾加 `--neuron_backend torch`。

缓存只需生成一次，完成后即可反复训练。生成或重建时，直接从原数据写入 SSD；中断后重跑同一命令会继续：

```bash
python -m vision.alignment_ft.cache --dataset imnet --data_dir "$PWD/data" --cache_dir /newdata/SpikeCLIP/cache/imnet
python -m vision.alignment_ft.cache --dataset cub --data_dir "$PWD/data" --cache_dir /newdata/SpikeCLIP/cache/cub
```

学生输入和教师特征均以 FP32 保存。

## 可选：指定 GPU 或调整训练参数

只使用编号为 2 的 GPU，例如运行预训练：

```bash
CUDA_VISIBLE_DEVICES=2 bash vision/alignment_ft/bash/alignment.sh
```

使用编号为 0、1、2 的三张 GPU：

```bash
CUDA_VISIBLE_DEVICES=0,1,2 NPROC_PER_NODE=3 CACHE_DIR=/newdata/SpikeCLIP/cache/imnet bash vision/alignment_ft/bash/alignment.sh
CUDA_VISIBLE_DEVICES=0,1,2 NPROC_PER_NODE=3 CACHE_DIR=/newdata/SpikeCLIP/cache/cub bash vision/alignment_ft/bash/dual_ft.sh --dataset cub
```

显存不够时，在命令末尾减小每张 GPU 的 batch size，例如：

```bash
bash vision/alignment_ft/bash/alignment.sh --batchsize 64
CACHE_DIR=/newdata/SpikeCLIP/cache/cub bash vision/alignment_ft/bash/dual_ft.sh --dataset cub --batchsize 64
```

只想先试跑一轮，可以加上 `--epoches 1`：

```bash
bash vision/alignment_ft/bash/alignment.sh --epoches 1 --batchsize 64
```

试跑完成后，正式训练时去掉 `--epoches 1`。

## 查看训练日志

预训练和微调都会在 checkpoint 所在目录保存 `train.log`，同时输出到终端。
默认每 50 个 batch 打印一次，每个 epoch 的最后一个 batch 也会打印。
每行开头是精确到秒的时间，后面仅显示 `batch、progress、loss、lr、elapsed`。

改成每 10 个 batch 打印一次：

```bash
bash vision/alignment_ft/bash/alignment.sh --log_interval 10
CACHE_DIR=/newdata/SpikeCLIP/cache/cub bash vision/alignment_ft/bash/dual_ft.sh --dataset cub --log_interval 10
```
