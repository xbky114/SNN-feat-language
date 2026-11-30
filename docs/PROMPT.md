# OVD 提示词

`eval_ann.py` 和 `eval_snn.py` 通过 `--prompt` 选择策略，默认 `basic`。以 FSOD 的 fruit 为例：

| 参数 | 一条示例提示词 | 类别向量 |
|---|---|---|
| `basic` | `a fruit` | 编码后归一化 |
| `shine` | `a watermelon, which is a fruit, which is a food` | 按 SHiNe 的完整叶到根路径编码，对经过目标类的各条路径取原始投影均值，再归一化 |
| `children` | `a fruit, specifically watermelon` | 对每个直接子类生成一句，逐句归一化后取均值，再归一化；叶类使用 `a {name}` |

每个类别的文本向量供检测打分、selectivity 和 semantic depth 共用。官方 B/16 的上下文长度为 16 个 token。Hugging Face 的 CLIP 分词器保留句首、最多 14 个正文 token 和句末 EOS，文本向量取自 EOS。SHiNe 路径从叶到根，因此较长路径尾部的上位词可能被截断。Scenic 直接取前 16 个 token，长句可能丢失 EOS，导致 CLIP 在句首池化，不同物种得到相同向量。与 Scenic 的文本及 logits 对齐适用于能完整容纳的短句。
