"""Evaluate ANN CLIP on the fixed three-level hierarchy."""
import argparse
import json
from pathlib import Path

import torch

from CLIPs import get_clip
from baselines.common.splits import evaluation_loader
from dataloader import DATASETS
from prompt import build_vanilla_prompt, encode_enriched_prompts


@torch.no_grad()
def evaluate(model, loader, device="cpu", enriched_prompt=False):
    dataset = loader.dataset
    names = dataset.class_names
    levels = list(names)
    index = {level: {name: i for i, name in enumerate(names[level])} for level in levels}
    prompts = {
        "basic": [build_vanilla_prompt(name) for name in names["basic"]],
        "subordinate": [build_vanilla_prompt(name) for name in names["subordinate"]],
        "fine_grained": [build_vanilla_prompt(name) for name in names["fine_grained"]],
    }
    if enriched_prompt:
        text = encode_enriched_prompts(model, dataset, device)
    else:
        text = {level: model.encode_text(model.tokenize(prompts[level]).to(device)) for level in levels}
        text = {level: value / value.norm(dim=-1, keepdim=True) for level, value in text.items()}
    correct = {level: 0 for level in levels}
    selected = {level: 0 for level in levels}
    depth = 0.0
    total = 0
    for batch in loader:
        images = batch["image"].to(device)
        batch_size = images.shape[0]
        features = model.encode_image(images)
        features = features / features.norm(dim=-1, keepdim=True)
        logits = {level: model.logit_scale.exp() * features @ text[level].T for level in levels}
        targets = {level: torch.tensor([index[level][value] for value in batch[level]], device=device) for level in levels}
        path = torch.stack([logits[level][torch.arange(batch_size, device=device), targets[level]] for level in levels], dim=1)
        probabilities = path.softmax(dim=1)
        depth += (probabilities * torch.tensor([0.0, 0.5, 1.0], device=device)).sum(dim=1).sum().item()
        for i, level in enumerate(levels):
            correct[level] += (logits[level].argmax(dim=1) == targets[level]).sum().item()
            selected[level] += (path.argmax(dim=1) == i).sum().item()
        total += batch_size
    return {
        "samples": total,
        "semantic_depth": depth / total,
        "accuracy": {level: correct[level] / total for level in levels},
        "selectivity": {level: selected[level] / total for level in levels},
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--data", required=True)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--enriched-prompt", action="store_true")
    parser.add_argument("--manifest", type=Path, help="Evaluate on a saved Ridge split")
    args = parser.parse_args()
    model = get_clip(args.clip, device=args.device).eval()
    loader, _ = evaluation_loader(args, model.input_resolution, shuffle=True)
    summary = evaluate(model, loader, args.device, enriched_prompt=args.enriched_prompt)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
