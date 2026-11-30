# SHiNe 检测数据集

`--dataset fsod` 选择 FSOD test 的三层标签。传给评测脚本的 `--data` 目录下应有 `images/part_1`、`images/part_2` 和 `annotations/fsod_test_fixed_l3.json`。适配器也可从 SHiNe 子模块读取发布的同一套细粒度 FSOD 标注。

`--dataset inatloc` 选择 iNatLoc val + test 的六层标签。传入解包后的 iNat 数据根目录，包含 `annotations/inat_val_test_l6.json` 以及标注所引用的图像路径。原始字符串图像 ID、原图尺寸和实例框随样本保留。

两套适配器均从 SHiNe 子模块加载类别 ID、名称和祖先关系。每个实例的细粒度类别通过发布的层级映射到完整路径。`get_snn` 单独接收 `--calibration-dir`，递归读取其中的校准图像，应用与评测相同的检测器预处理。数据下载说明见 [SHiNe](https://github.com/naver/shine#datasets-preparation)。
