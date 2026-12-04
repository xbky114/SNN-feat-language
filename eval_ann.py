"""Evaluate an ANN detector on the SHiNe hierarchy."""

import argparse
import json
from pathlib import Path

import torch

from dataloader import DATASETS, build_dataloader
from detection_metrics import DetectionMetrics
from detectors import DETECTORS, get_detector
from evaluation_log import evaluation_log
from prompt import PROMPT_STRATEGIES, encode_prompts


@torch.inference_mode()
def evaluate(model, loader, device, strategy, timesteps=1, print_interval=20, log=None, *, nms_iou=None):
    """Run the same patch heads and evaluator for every ANN or SNN readout."""
    if min(timesteps, print_interval) < 1:
        raise ValueError("timesteps and print_interval must be positive")
    categories = loader.dataset.categories
    text = encode_prompts(model, loader.dataset, strategy)
    levels = list(categories)
    query_counts = [len(categories[level]) for level in levels]
    queries = torch.cat([text[level] for level in levels]).to(device)
    metrics = [DetectionMetrics(categories, nms_iou=nms_iou) for _ in range(timesteps)]
    samples = 0
    for batch_no, batch in enumerate(loader, 1):
        images = batch["image"].to(device)
        for step, features in enumerate(model.visual_steps(images, timesteps)):
            boxes, regions, logits = model.predict(features, queries)
            by_level = dict(zip(levels, logits.split(query_counts, dim=-1)))
            metrics[step].update(batch["targets"], boxes, regions, by_level, text)
        samples += images.shape[0]
        if log is not None and (batch_no == 1 or batch_no % print_interval == 0):
            stats = json.dumps(metrics[-1].path_summary(), allow_nan=False)
            print(f"batch={batch_no} samples={samples} timestep={timesteps} {stats}",
                  file=log, flush=True)
    if log is not None:
        print(f"computing mAP50 samples={samples} timesteps={timesteps}", file=log, flush=True)
    return [metric.compute() for metric in metrics]


def positive_interval(value):
    interval = int(value)
    if interval < 1:
        raise argparse.ArgumentTypeError("print interval must be positive")
    return interval


def iou_threshold(value):
    iou = float(value)
    if not 0 <= iou <= 1:
        raise argparse.ArgumentTypeError("NMS IoU must be between 0 and 1")
    return iou


def evaluation_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", required=True, help="Root of the released SHiNe dataset")
    parser.add_argument("--detector", choices=DETECTORS, default="owlvit-base-patch16")
    parser.add_argument("--prompt", choices=PROMPT_STRATEGIES, default="basic")
    nms = parser.add_mutually_exclusive_group()
    nms.add_argument("--nms-iou", type=iou_threshold,
                     help="Enable per-class NMS at this IoU before global Top-300")
    nms.add_argument("--no-nms", dest="nms_iou", action="store_const", const=None,
                     help="Use the default Scenic Top-300 without NMS")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--print-interval", type=positive_interval, default=20,
                        help="Log progress every N batches (default: 20)")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser


def load_experiment(args):
    detector = get_detector(args.detector, device=args.device).eval()
    loader = build_dataloader(args.dataset, args.data, detector.preprocess,
                              batch_size=args.batch_size, num_workers=args.workers)
    return detector, loader


def save_metrics(args, result, log=None):
    _, checkpoint, revision = DETECTORS[args.detector]
    summary = {"dataset": args.dataset, "detector": args.detector,
               "checkpoint": checkpoint, "revision": revision, "prompt": args.prompt,
               "nms_iou": args.nms_iou, **result}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    final = json.dumps(summary.get("final", summary), allow_nan=False)
    print(final)
    if log is not None:
        print(final, file=log, flush=True)


def main():
    args = evaluation_parser(__doc__).parse_args()
    with evaluation_log(args.output_dir, "evaluation.log", args) as log:
        model, loader = load_experiment(args)
        result, = evaluate(model, loader, args.device, args.prompt,
                           print_interval=args.print_interval, log=log, nms_iou=args.nms_iou)
        save_metrics(args, {"model": "ANN", **result}, log)


if __name__ == "__main__":
    main()
