"""Build per-category text embeddings in the dataset's released vocabulary order."""
from collections import defaultdict

import torch
import torch.nn.functional as F


PROMPT_STRATEGIES = ("basic", "shine", "children")


def _encode(model, sentences):
    # Bound text-encoder activations for the full iNatLoc vocabularies.
    return torch.cat([model.encode_text(sentences[start:start + 64])
                      for start in range(0, len(sentences), 64)])


def _shine(model, dataset):
    levels = list(dataset.categories)
    sentences = []
    descendants = {level: defaultdict(list) for level in levels}
    for leaf in dataset.categories[levels[-1]]:
        path = dataset.paths[leaf]
        names = []
        for level, class_id in zip(levels, path):
            names.append(dataset.categories[level][class_id])
            descendants[level][class_id].append(len(sentences))
        sentences.append("a " + ", which is a ".join(reversed(names)))

    # Each descendant leaf contributes a unit vector to its ancestors' means.
    leaf_features = F.normalize(_encode(model, sentences), dim=-1)
    result = {}
    for level, classes in dataset.categories.items():
        means = [leaf_features[descendants[level][class_id]].mean(0) for class_id in classes]
        result[level] = F.normalize(torch.stack(means), dim=-1)
    return result


def _children(model, dataset):
    levels = list(dataset.categories)
    result = {}
    for index, level in enumerate(levels):
        child_names = defaultdict(list)
        if index + 1 < len(levels):
            child_level = levels[index + 1]
            for child_id, name in dataset.categories[child_level].items():
                child_names[dataset.parent[child_level][child_id]].append(name)

        sentences, counts = [], []
        for class_id, name in dataset.categories[level].items():
            children = child_names[class_id]
            prompts = [f"a {name}, specifically {child}" for child in children] or [f"a {name}"]
            sentences.extend(prompts)
            counts.append(len(prompts))
        features = F.normalize(_encode(model, sentences), dim=-1)
        means = [group.mean(0) for group in features.split(counts)]
        result[level] = F.normalize(torch.stack(means), dim=-1)
    return result


@torch.no_grad()
def encode_prompts(model, dataset, strategy):
    """Return a [categories, text dimensions] unit-vector matrix per level."""
    if strategy == "basic":
        return {
            level: F.normalize(_encode(model, [f"a {name}" for name in names.values()]), dim=-1)
            for level, names in dataset.categories.items()
        }
    if strategy == "shine":
        return _shine(model, dataset)
    if strategy == "children":
        return _children(model, dataset)
    raise ValueError(f"Unknown prompt strategy {strategy!r}")
