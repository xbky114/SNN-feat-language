# 训练命令

先激活环境，并进入仓库根目录：

```bash
conda activate spikeclip
cd /data/home/bky/SpikeCLIP
export CACHE_DIR=/newdata/SpikeCLIP/cache/imnet
```

训练从 `/newdata/SpikeCLIP/cache/` 读取缓存，无需复制原图。

预训练（ImageNet，200 轮）：

```bash
bash vision/alignment_ft/bash/alignment.sh
```

结束后，将终端打印的保存目录填入下面的路径：

```bash
export VISION_PATH="$PWD/output/imnet/alignment/本次时间目录/model_best.pth.tar"
```

选择 CUB 微调（400 轮）：

```bash
CACHE_DIR=/newdata/SpikeCLIP/cache/cub bash vision/alignment_ft/bash/dual_ft.sh --dataset cub
```

或者选择 ImageNet 微调（400 轮）：

```bash
bash vision/alignment_ft/bash/dual_ft.sh --dataset imnet
```

多 GPU 和调整 batch size 的示例见[仓库 README](../../../README.md)。
