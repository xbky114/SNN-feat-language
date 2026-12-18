"""Evaluate an ANN detector on the SHiNe hierarchy.

Report per-level mAP50 and GT-box Acc, class-agnostic ABO and R50, and semantic metrics.
"""

import argparse
from contextlib import ExitStack, contextmanager
import json
from pathlib import Path

import torch

from dataloader import DATASETS, build_dataloader
from detection_metrics import DetectionMetrics, ImageGroundTruth
from detectors import DETECTORS, get_detector
from detectors.owlvit_visual import resolve_ann_precision
from evaluation_log import evaluation_log
from prompt import PROMPT_STRATEGIES, encode_prompts


def evaluate(model, loader, device, strategy, timesteps=1, print_interval=20, log=None, *, nms_iou=None):
    """Evaluate a single prompt strategy and return its time-ordered readouts."""
    logs = {strategy: log} if log is not None else {}
    results = evaluate_prompts(model, loader, device, [strategy], timesteps, print_interval,
                               logs, nms_iou=nms_iou)
    return results[strategy]


@torch.inference_mode()
def evaluate_prompts(model, loader, device, prompts, timesteps=1, print_interval=20, logs=None, *,
                     nms_iou=None, shard_dir=None):
    """Score ANN or SNN readouts, optionally saving matches and GT totals for global evaluation."""
    if min(timesteps, print_interval) < 1:
        raise ValueError("timesteps and print_interval must be positive")
    categories = loader.dataset.categories
    levels = list(categories)
    query_counts = [len(categories[level]) for level in levels]
    queries_by_prompt = {}
    metrics = {}
    for prompt in dict.fromkeys(prompts):
        text = encode_prompts(model, loader.dataset, prompt)
        queries_by_prompt[prompt] = (text, torch.cat([text[level] for level in levels]).to(device))
        metrics[prompt] = [
            DetectionMetrics(categories, nms_iou=nms_iou,
                             database=shard_dir / f"{prompt}-{step}.sqlite" if shard_dir else "")
            for step in range(1, timesteps + 1)
        ]
    logs = logs or {}
    samples = 0
    for batch_no, batch in enumerate(loader, 1):
        images = batch["image"].to(device)
        ground_truth = None
        for step, features in enumerate(model.visual_steps(images, timesteps)):
            for prompt, (text, queries) in queries_by_prompt.items():
                boxes, regions, logits = model.predict(features, queries)
                # The patch grid is fixed even when the predicted boxes move between readouts.
                if ground_truth is None:
                    ground_truth = [ImageGroundTruth(target, boxes.shape[1], boxes.device)
                                    for target in batch["targets"]]
                by_level = dict(zip(levels, logits.split(query_counts, dim=-1)))
                metrics[prompt][step].update(batch["targets"], boxes, regions, by_level, text,
                                             ground_truth=ground_truth)
        samples += images.shape[0]
        if batch_no == 1 or batch_no % print_interval == 0:
            for prompt, log in logs.items():
                stats = json.dumps(metrics[prompt][-1].path_summary(), allow_nan=False)
                print(f"batch={batch_no} samples={samples} timestep={timesteps} {stats}",
                      file=log, flush=True)
    if shard_dir is not None:
        for prompt, steps in metrics.items():
            for metric in steps:
                metric.finish_shard()
            if prompt in logs:
                print(f"shard complete samples={samples} timesteps={timesteps}", file=logs[prompt], flush=True)
        return
    for log in logs.values():
        print(f"computing mAP50 samples={samples} timesteps={timesteps}", file=log, flush=True)
    return {prompt: [metric.compute() for metric in steps] for prompt, steps in metrics.items()}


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


def evaluation_parser(description, *, single_prompt_alias=True, multi_gpu=False):
    parser = argparse.ArgumentParser(description=description, allow_abbrev=False)
    parser.add_argument("--dataset", choices=DATASETS, required=True)
    parser.add_argument("--data", required=True, help="Root of the released SHiNe dataset")
    parser.add_argument("--detector", choices=DETECTORS, default="owlvit-base-patch16")
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--prompts", nargs="+", choices=PROMPT_STRATEGIES, default=list(PROMPT_STRATEGIES),
                         help="Prompt strategies to evaluate together (default: all three)")
    if single_prompt_alias:
        prompts.add_argument("--prompt", dest="prompts", nargs=1, choices=PROMPT_STRATEGIES,
                             help="Evaluate a single prompt strategy")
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
    device = parser.add_mutually_exclusive_group()
    default_device = "cuda" if torch.cuda.is_available() else "cpu"
    device.add_argument("--device", default=None if multi_gpu else default_device)
    if multi_gpu:
        device.add_argument("--devices", nargs="+", type=int, metavar="ID",
                            help="Visible CUDA device indices, e.g. --devices 0 2. "
                                 "--batch-size and --workers apply to each GPU.")
    return parser


def load_experiment(args, *, rank=0, world_size=1):
    detector = get_detector(args.detector, device=args.device).eval()
    loader = build_dataloader(args.dataset, args.data, detector.preprocess,
                              batch_size=args.batch_size, num_workers=args.workers,
                              rank=rank, world_size=world_size, max_samples=getattr(args, "max_samples", None))
    return detector, loader


@contextmanager
def prompt_outputs(args, *, log_filename="evaluation.log"):
    """Open an experiment log and select the metrics directory for each prompt."""
    prompts = list(dict.fromkeys(args.prompts))
    outputs, logs = {}, {}
    with ExitStack() as stack:
        for prompt in prompts:
            output = argparse.Namespace(**vars(args))
            output.prompt = prompt
            if len(prompts) > 1:
                output.output_dir = args.output_dir / prompt
            outputs[prompt] = output
            logs[prompt] = stack.enter_context(evaluation_log(output.output_dir, log_filename, output))
        yield outputs, logs


def save_metrics(args, result, log=None):
    _, checkpoint, revision = DETECTORS[args.detector]
    summary = {"dataset": args.dataset, "detector": args.detector,
               "checkpoint": checkpoint, "revision": revision, "prompt": args.prompt,
               "nms_iou": args.nms_iou, "ap_category_filter": "verified_per_image", **result}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    final = json.dumps(summary.get("final", summary), allow_nan=False)
    print(final)
    if log is not None:
        print(final, file=log, flush=True)


def main():
    parser = evaluation_parser(__doc__)
    parser.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto",
                        help="Use FP16 with Flash Attention, or the FP32 reference path "
                             "(auto selects FP16 when CUDA Flash Attention is available)")
    args = parser.parse_args()
    try:
        args.precision = resolve_ann_precision(args.precision, args.device)
    except ValueError as error:
        parser.error(str(error))
    with prompt_outputs(args) as (outputs, logs):
        model, loader = load_experiment(args)
        if args.precision == "fp16":
            model.enable_fp16_flash_attention()
        results = evaluate_prompts(model, loader, args.device, args.prompts,
                                   print_interval=args.print_interval, logs=logs, nms_iou=args.nms_iou)
        attention = "flash" if args.precision == "fp16" else "eager"
        for prompt, (result,) in results.items():
            save_metrics(outputs[prompt], {"model": "ANN", "precision": args.precision,
                                          "attention": attention, **result}, logs[prompt])


if __name__ == "__main__":
    main()
