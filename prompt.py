"""Prompt construction for fixed three-level datasets."""


def build_vanilla_prompt(text: str) -> str:
    """Build the default photo prompt."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    return f"a photo of {text}"


def build_enriched_prompt(text: str, level: str, class_names: dict, parent: dict) -> list[str]:
    """Return full leaf-to-root prompts for every leaf below this class.

    Levels are basic (root), subordinate (middle), and fine_grained (leaf).
    Leaf order follows class_names, and each leaf contributes exactly once.
    """
    if level not in class_names or text not in class_names[level]:
        raise ValueError(f"Unknown class {text!r} at level {level!r}")
    prompts = []
    for leaf in class_names["fine_grained"]:
        middle = parent["fine_grained"][leaf]
        root = parent["subordinate"][middle]
        path = {"fine_grained": leaf, "subordinate": middle, "basic": root}
        if path[level] == text:
            prompts.append(f"a {leaf}, which is a {middle}, which is a {root}")
    if not prompts:
        raise ValueError(f"Class {text!r} has no fine-grained descendants")
    return prompts


def encode_enriched_prompts(model, dataset, device):
    """Encode normalized prompt ensembles, yielding one vector per class."""
    import torch

    result = {}
    for level, names in dataset.class_names.items():
        embeddings = []
        for name in names:
            prompts = build_enriched_prompt(name, level, dataset.class_names, dataset.parent)
            features = model.encode_text(model.tokenize(prompts).to(device))
            features = features / features.norm(dim=-1, keepdim=True)
            mean = features.mean(dim=0)
            embeddings.append(mean / mean.norm())
        result[level] = torch.stack(embeddings)
    return result
