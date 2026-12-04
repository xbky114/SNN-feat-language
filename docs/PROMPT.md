# OVD 提示词

`eval_ann.py` 和 `eval_snn.py` 通过 `--prompts` 选择一项或多项策略，默认执行全部三项。ANN 也支持用 `--prompt basic` 选择单项。下表以 FSOD 的 fruit 为例。

| 参数 | 一条示例提示词 | 类别向量 |
|---|---|---|
| `basic` | `a fruit` | 编码后归一化 |
| `shine` | `a watermelon, which is a fruit, which is a food` | 对经过目标类的每条叶到 L1 路径生成一句，逐句 L2 归一化后等权取均值，再做 L2 归一化 |
| `children` | `a fruit, specifically watermelon` | 对每个直接子类生成一句，逐句归一化后取均值，再归一化；叶类使用 `a {name}` |

SHiNe 使用发布词表中的层级。FSOD 的路径止于 L1 大类，iNatLoc 的路径止于 L1 的门，因此句中不含所有动物共享的 Animalia。叶类使用自身的唯一路径，其他类共用各后代叶子的句向量。[SHiNe 附录 C.1 与 C.4](https://openaccess.thecvf.com/content/CVPR2024/supplemental/Liu_SHiNe_Semantic_Hierarchy_CVPR_2024_supplemental.pdf)

每个类别的文本向量供检测打分、selectivity 和 semantic depth 共用。OWLv2 B/16 的上下文长度为 16 个 token。分词器保留句首、最多 14 个正文 token 和句末 EOS，文本向量取自 EOS。用该分词器检查发布词表，FSOD 的 200 条路径中有 50 条超长，iNatLoc 的 500 条路径全部超长。超长时靠近 L1 的上位词会被截断。
