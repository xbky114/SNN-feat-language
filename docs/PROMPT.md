# Prompt

`prompt.py` 提供两种提示词构建方式：

```python
from prompt import build_vanilla_prompt, build_enriched_prompt

build_vanilla_prompt("dog")
# "a photo of dog"

build_enriched_prompt(text, level, class_names, parent)
# 返回该类别下所有叶子类别的完整路径提示词列表
```

`build_vanilla_prompt` 的 `text` 必须为非空字符串。

`build_enriched_prompt` 使用数据集的 `class_names` 和 `parent` 映射。
层级为 `basic`（根）、`subordinate`（中间）、`fine_grained`（叶子）。
每个叶子构建一条提示词，例如：

```text
a labrador, which is a dog, which is a animal
```

叶子类别只返回自身提示词；中间类别和根类别返回所有后代叶子的提示词。
评估时逐条归一化 text embedding，取平均，再归一化，得到该类别的 embedding。

`eval_ann.py` 和 `eval_snn.py` 默认使用 vanilla prompt，添加
`--enriched-prompt` 即启用 enriched prompt ensemble。
