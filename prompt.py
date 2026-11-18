"""Prompt construction for fixed three-level datasets."""


def build_vanilla_prompt(text: str) -> str:
    """Build the default photo prompt."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("text must be a non-empty string")
    return f"a photo of {text}"


def build_enriched_prompt(text: str, level: str, class_names: dict, parent: dict) -> list[str]:
    """Enrich a class with each immediate child, in class_names order.

    Leaves use their own photo prompt. Each non-leaf contributes one prompt
    per direct child, without including ancestors or deeper descendants.
    """
    child_levels = {"basic": "subordinate", "subordinate": "fine_grained"}
    if level not in ("basic", "subordinate", "fine_grained") or text not in class_names.get(level, []):
        raise ValueError(f"Unknown class {text!r} at level {level!r}")
    if level == "fine_grained":
        return [f"A photo of {text}."]
    child_level = child_levels[level]
    prompts = [
        f"A photo of {text}, specifically {child}."
        for child in class_names[child_level]
        if parent[child_level][child] == text
    ]
    if not prompts:
        raise ValueError(f"Class {text!r} has no immediate children")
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
