"""Evaluate an ANN detector on the SHiNe hierarchy."""

import argparse
import json
from pathlib import Path

import torch

from dataloader import DATASETS, build_dataloader
from detection_metrics import DetectionMetrics
from detectors import get_detector
from prompt import PROMPT_STRATEGIES, encode_prompts


@torch.inference_mode()
def evaluate(model, loader, device, strategy, timesteps=1):
    """Run the same patch heads and evaluator for every ANN or SNN readout."""
    if timesteps < 1:
        raise ValueError("timesteps must be positive")
    categories = loader.dataset.categories
    text = encode_prompts(model, loader.dataset, strategy)
    levels = list(categories)
    query_counts = [len(categories[level]) for level in levels]
    queries = torch.cat([text[level] for level in levels]).to(device)
    metrics = [DetectionMetrics(categories) for _ in range(timesteps)]
    for batch in loader:
        images = batch["image"].to(device)
        for step, features in enumerate(model.visual_steps(images, timesteps)):
            boxes, regions, logits = model.predict(features, queries)
            by_level = dict(zip(levels, logits.split(query_counts, dim=-1)))
            metrics[step].update(batch["targets"], boxes, regions, by_level, text)
    return [metric.compute() for metric in metrics]


def evaluation_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", required=True, help="Root of the released SHiNe dataset")
    parser.add_argument("--detector", default="owlvit-base-patch16")
    parser.add_argument("--checkpoint", help="Local detector checkpoint directory or Hub model ID")
    parser.add_argument("--prompt", choices=PROMPT_STRATEGIES, default="basic")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def load_experiment(args):
    detector = get_detector(args.detector, device=args.device, checkpoint=args.checkpoint).eval()
    loader = build_dataloader(args.dataset, args.data, detector.preprocess,
                              batch_size=args.batch_size, num_workers=args.workers)
    return detector, loader


def save_metrics(args, result):
    summary = {"dataset": args.dataset, "detector": args.detector, "checkpoint": args.checkpoint,
               "prompt": args.prompt, **result}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary.get("final", summary), allow_nan=False))


def main():
    args = evaluation_parser(__doc__).parse_args()
    model, loader = load_experiment(args)
    result, = evaluate(model, loader, args.device, args.prompt)
    save_metrics(args, {"model": "ANN", **result})


if __name__ == "__main__":
    main()
