# 实验指南

[快速启动](#快速启动) · [查看产物](#查看产物) · [参数参考](#参数参考) · [SpikeCLIP](#spikeclip)

## 快速启动

以下命令在仓库根目录运行，以 ImageNet-3L 和 RN50 为例。只跑 ANN 时，完成准备后执行第一条评测命令即可。已有转换文件时，可直接跳到 SNN 评测。

### 准备环境和输入

已有项目环境时用 `conda activate llava`。新建环境可参考下面的版本组合，按机器选择匹配的 PyTorch 构建。

```bash
conda create -n llava python=3.10 -y
conda activate llava
python -m pip install torch==2.1.2 torchvision==0.16.2 'numpy<2' Pillow ftfy regex packaging tqdm PyYAML
```

若尚未拉取标注子模块，执行 `git submodule update --init -- FreeGrainLearning`。原图需另备。把示例中的 `data/imagenet` 换成图片根目录，确保从该目录出发，按清单第一列的相对路径能找到图片。其他数据集见[输入路径](#输入路径)。

CLIP 加载器在 `~/.cache/clip/` 检查权重，文件缺失或校验失败时会尝试下载。离线运行前按后端准备 `RN50.pt`、`ViT-L-14.pt` 或 `ViT-B-16.pt`。只加载可信来源的模型文件，SNN 加载器会反序列化 Python 对象。

### 运行分类

下面的命令使用 CUDA。仅使用 CPU 时，将 `--device cuda` 统一换成 `--device cpu`。每条命令成功后再执行下一步。

```bash
python eval_ann.py --dataset imnet --data data/imagenet --clip openai_rn50 \
  --device cuda --batch-size 32 --output-dir results/rn50_ann

python get_snn.py --dataset imnet --data data/imagenet --clip openai_rn50 \
  --meth DCGS --params to_snn/conversion_param_templates/DCGS.yaml \
  --device cuda --batch-size 32 --output weights/rn50_dcgs.pt

python eval_snn.py --dataset imnet --data data/imagenet --clip openai_rn50 \
  --snn weights/rn50_dcgs.pt --coding rate_coding --T 8 \
  --device cuda --batch-size 32 --output-dir results/rn50_dcgs
```

**校准和分类默认使用同一份 `val` 清单。** 需要独立校准集时，通过 [`convert_clip`](ANN_AND_SNN.md#conversion-methods) 传入单独的加载器。评测的 `--T 8` 指每张图运行 8 步，和转换配置里的 `time_steps` 分开设置。两次分类都会遍历整份清单。

ANN 结束时在终端打印汇总，转换时终端显示进度和保存路径。SNN 运行期间可在另一终端执行 `tail -f results/rn50_dcgs/evaluation.log`。中途日志只统计已处理样本在最后一步的均值。

### 单独统计运算量

分类命令不生成运算量文件。ANN 统计只需指定后端。SNN 统计复用视觉模型，需指定图片和步数。

```bash
python eval_ann_flops.py --clip openai_rn50 --output-dir results/rn50_ann

python eval_snn_sop.py --dataset imnet --data data/imagenet \
  --snn weights/rn50_dcgs.pt --T 8 --n-sop 512 --image-size 224 \
  --batch-size 32 --output-dir results/rn50_dcgs
```

## 查看产物

转换文件由 `--output` 指定，评测文件写入各自的 `--output-dir`。程序不会自动给每次运行编号。**重跑会覆盖同名文件**，更换模型、数据、提示词或步数时请换目录。按 Ctrl+C 中断后需从头运行。新一轮结束前，目录里可能还留着上一次的 JSON。

| 示例中的文件 | 内容与写入时机 |
| --- | --- |
| `results/rn50_ann/metrics.json` | ANN 遍历完成后写入样本数和三项汇总指标 |
| `weights/rn50_dcgs.pt` | 转换后保存的视觉模型，不含文本编码器。DCGS 只写模型文件 |
| 转换文件同名的 `.json` | MMSE 和 ECMT 在模型保存后另写报告。MMSE 按层记录输入最大值 `max_pre_act`、最小误差 `min_MSE` 和各候选误差 `MSEs`。ECMT 记录配置 `params`、替换位置 `targets` 和阈值 `thresholds` |
| `results/rn50_dcgs/metrics.json` | SNN 分类结束后写入逐步指标。`evaluation.log` 的最后一行记录末步汇总 |
| `results/rn50_ann/flops.json` | ANN 运算量统计完成后写入后端 `clip`、输入边长 `image_size` 和每图乘加次数 `flops_per_image` |
| `results/rn50_dcgs/sop.json` | 达到图片配额或读完整份清单后写入。`sop.log` 末行记录实际图片数和步数 |

### 提取指标

下面的只读示例按步提取细粒度准确率和语义深度。查看其他实验时，替换第一行的文件路径。

```bash
python - results/rn50_dcgs/metrics.json <<'PY'
import json
import sys
from pathlib import Path

report = json.loads(Path(sys.argv[1]).read_text())
for row in report["per_timestep"]:
    print(row["timestep"], row["accuracy"]["fine_grained"], row["semantic_depth"])
PY
```

ANN 的指标在 JSON 顶层。SNN 的 `per_timestep` 从第 1 步开始，`final` 等于最后一项。`samples` 是实际评测的图片数。两种模型的指标都按图片取平均。

| 字段 | 含义 |
| --- | --- |
| `accuracy` | 各层在本层全部类别中选对的比例 |
| `selectivity` | 三个真实标签中，各层得分最高的比例 |
| `semantic_depth` | 三个真实标签的得分经 softmax 后按层级加权的均值，范围为 0 到 1 |

前两项都以 `basic`、`subordinate`、`fine_grained` 为键。计算过程见[数据流](DATA_FLOW.md#从指标反查得分)。

读取 `sop.json` 时，把示例的输出字段换成 `row["flops_per_image"]` 和 `row["sop_per_image"]`。两者分别是该步每张图新增的稠密乘加次数和突触操作次数。统计范围见[运算量口径](FLOPS_AND_SOP.md)。

### 确认写入完整

先确认命令正常退出，文件修改时间属于本次运行，JSON 能完整解析。分类的 `samples` 应与清单非空行数一致。SNN 分类和运算量文件的 `timesteps` 应等于 `--T`，`per_timestep` 的步号应从 1 连续到该值。`sop_samples` 取 `--n-sop` 与清单图片数中的较小值。

## 参数参考

### 输入路径

`--dataset` 选择数据集，`--data` 指定图片根目录。[标注清单](DATA_FLOW.md#一张图如何对应三个标签)和名称表的位置固定，不随 `--data` 改变。

| `--dataset` | `--data` 示例 | 还需准备 |
| --- | --- | --- |
| `imnet` | `data/imagenet` | 按 `imagenet-F-val.txt` 相对路径放置 ImageNet 验证图片 |
| `inat` | `data/inat21` | 保留分类目录名，另备 `data/metadata/inat21_names.json` |
| `cub` | `data/cub` | 依次查找 `test/`、`images/`、`CUB_200_2011/images/` 或 `data/test-*.parquet`，另备 `data/metadata/cub_names.json` |

[拟合 Ridge](../baselines/README.md#从训练集抽样拟合-ridge) 还需准备对应的训练清单和训练图片。CUB 支持与 `test/` 并列的 `train/`、包含全部图片的原始 `images/` 目录或 `data/train-*.parquet`。

两份名称表未纳入 Git。请从项目环境复制与标注 ID 匹配的文件，两者都要求 `schema_version=1`。若使用 CUB 的 Parquet 文件，另执行 `python -m pip install pyarrow`。

### 命令行

下表列出五个入口的全部必填参数，以及可选设备和批大小的默认值。设备“自动”表示 CUDA 可用时选 `cuda`，否则选 `cpu`。也可指定 `cuda:0` 等设备。

| 入口 | 必填参数 | `--device` | `--batch-size`（张） |
| --- | --- | --- | --- |
| `eval_ann.py` | `--dataset --data --clip --output-dir` | 自动 | 128 |
| `get_snn.py` | `--dataset --data --clip --meth --params` | `cpu` | 128 |
| `eval_snn.py` | `--dataset --data --clip --snn --coding --T --output-dir` | 自动 | 32 |
| `eval_ann_flops.py` | `--clip` | `cpu` | 不适用 |
| `eval_snn_sop.py` | `--dataset --data --snn --T --output-dir` | 自动 | 32 |

| 参数 | 取值和作用 |
| --- | --- |
| `--clip` | 后端名为 `openai_rn50`、`openai_vit_L_14` 或 `openai_vit_B_16`。SNN 分类时须与视觉模型的投影维度和池化方式匹配 |
| `--snn` | 已封装的视觉模型文件路径，分类和 SOP 统计使用 |
| `--output-dir` | 结果目录。仅 ANN 运算量统计可省略，默认 `results/<clip>_ann/` |
| `--output` | 转换文件路径，默认 `snn_mth_var_channel.pt`，不会随方法自动改名 |
| `--batch-size`、`--workers` | 所有读图入口可设。每批图片数取正整数，加载进程数默认 4，设 0 在主进程读取 |
| `--enriched-prompt` | 两个分类入口可用的开关，默认关闭。开启后使用[直接子类提示词](PROMPT.md) |
| `--T`、`--coding` | SNN 步数取正整数。分类还需指定 `rate_coding`（前缀均值）或 `differential_coding`（按步号倒数累加），不会自动继承转换配置 |
| `--print-interval` | SNN 分类和 SOP 的日志间隔，默认 20 批，请用正整数。SOP 还会记录第一批 |
| `--n-sop`、`--image-size` | 仅 SOP 使用。默认最多抽取 512 张，输入边长默认为 224 像素，两者均取正整数。分辨率应与分类一致 |
| `--meth`、`--params` | 转换方法名和对应 YAML 路径，见下表 |

### 转换配置

`--meth` 区分大小写。`--params` 只读取指定文件，不合并其他配置。YAML 顶层为键值映射，未知字段会报错。下表区分[仓库模板](../to_snn/conversion_param_templates/)和省略字段时的取值。

| 方法与后端 | 模板中的字段和值 | 省略时 |
| --- | --- | --- |
| DCGS · RN50 | `neuron: MTH`、`num_thresholds: 4`、`time_steps: 256`、`threshold_mode: var`、`threshold_level: channel` | 依次为 `IF`、1、1、`99.9`、`layer` |
| MMSE · RN50 | `neuron: MTH`、`num_thresholds: 4`、`time_steps: 32`、`coding: rate_coding`、`search_start: 0.5`、`search_num: 10` | 六项均必填 |
| ECMT · ViT | `neuron: TwoSide`、`time_steps: 128`、`percent: 0.99`、`linear_num: 8`、`qkv_num: 8`、`softmax_num: 8`、`softmax_p: 0.0125`、`gap: 2.0`、`fused: true` | `time_steps` 为 8，`percent` 为 0.999，其余同模板 |

步数和阈值级数都取正整数。DCGS 和 MMSE 的 `neuron` 可选 `IF` 或 `MTH`，`num_thresholds` 控制 MTH 的阈值级数。

- **DCGS** 的 `threshold_level` 可选 `layer`、`channel` 或 `neuron`。`threshold_mode` 可选 `var`、`max` 或严格介于 0 和 100 之间的百分位数。`var` 求解阈值时使用 `time_steps`。
- **MMSE** 用 `time_steps` 和 `coding` 模拟编码，编码选项同分类。`search_start` 是搜索起点占该层输入最大值的比例，取值范围为 [0, 1)。`search_num` 是等距候选数，至少为 2。
- **ECMT** 固定用 `TwoSide`。`percent` 是校准分位数，取值范围为 (0.5, 1)。三个 `*_num` 分别控制线性层、QKV 和 Softmax 后的阈值级数。`softmax_p` 是固定阈值，`gap` 是级间缩放因子，均为正数。布尔值 `fused` 控制是否允许使用融合实现。`time_steps` 保存在模型配置中，评测步数仍由 `--T` 指定。

## SpikeCLIP

先执行 `python -m pip install spikingjelly==0.0.0.0.14` 安装依赖。已有封装好的视觉模型时，用 `openai_vit_B_16` 和 `rate_coding` 运行 SNN 分类。下面以 CUB 为例。

```bash
python eval_snn.py --dataset cub --data data/cub --clip openai_vit_B_16 \
  --snn weights/spikeclip_cub.pt --coding rate_coding --T 16 \
  --batch-size 16 --workers 0 --output-dir results/spikeclip_cub
```

只有原始视觉权重时，需先封装。本地辅助模块 `utils/convert_spikeclip.py` 未纳入 Git。若环境中有该模块，先创建 `weights/` 目录，再执行 `python -m utils.convert_spikeclip /path/to/model_best.pth.tar weights/spikeclip_cub.pt`。将第一个路径替换成匹配的视觉权重，第二个路径是输出文件。模型约束见[代码说明](ANN_AND_SNN.md#spikeclip-finetuned-spikingformer-visual)。
