# Prompt

`prompt.py` 提供两种提示词构建方式：

```python
from prompt import build_vanilla_prompt, build_enriched_prompt

build_vanilla_prompt("dog")
# "a photo of dog"

build_enriched_prompt(text, level, class_names, parent)
# 返回使用直接子类丰富的提示词列表
```

`build_vanilla_prompt` 的 `text` 必须为非空字符串。

`build_enriched_prompt` 使用数据集的 `class_names` 和 `parent` 映射。
层级为 `basic`（根）、`subordinate`（中间）、`fine_grained`（叶子）。
叶子类别只返回自身的 photo prompt；其他层级为每个直接子类构建一条提示词，不包含祖先或更深层后代。例如：

```text
labrador: ["A photo of labrador."]
dog: ["A photo of dog, specifically labrador.",
      "A photo of dog, specifically poodle."]
animal: ["A photo of animal, specifically dog.",
         "A photo of animal, specifically cat."]
```

评估时逐条归一化 text embedding，取平均，再归一化，得到该类别的 embedding。

`eval_ann.py` 和 `eval_snn.py` 默认使用 vanilla prompt，添加
`--enriched-prompt` 即启用 enriched prompt ensemble。
