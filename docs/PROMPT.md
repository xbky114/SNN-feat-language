# OVD 提示词

`eval_ann.py` 和 `eval_snn.py` 通过 `--prompt` 选择策略，默认 `basic`。以 FSOD 的 fruit 为例：

| 参数 | 一条示例提示词 | 类别向量 |
|---|---|---|
| `basic` | `a fruit` | 编码后归一化 |
| `shine` | `a watermelon, which is a fruit, which is a food` | 按 SHiNe 的完整叶到根路径编码，对经过目标类的各条路径取原始投影均值，再归一化 |
| `children` | `a fruit, specifically watermelon` | 对每个直接子类生成一句，逐句归一化后取均值，再归一化；叶类使用 `a {name}` |

每个类别的文本向量供检测打分、selectivity 和 semantic depth 共用。在官方 B/16 权重下，文本上下文长度为 16 个 token，较长路径的后部可能被截断。
