"""Shared runner for a single sweep or several passes over the same images."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from CLIPs import get_clip
from dataloader import DATASETS
from .features import supported_backends
from .metrics import SemanticMetrics
from .splits import evaluation_loader


def make_parser(description, *, fit=False, vit_only=False):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--clip", required=True, choices=supported_backends(vit_only=vit_only))
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--data", required=True, type=Path)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--manifest", type=Path, help="Reuse a saved Ridge split JSON")
    if fit:
        parser.add_argument("--holdout-fraction", type=float,
                            help="Reserve this fraction of val for evaluation and fit on the rest")
    else:
        parser.add_argument("--output-dir", type=Path, required=True)
        parser.add_argument("--enriched-prompt", action="store_true")
    return parser


def load_clip(args):
    return get_clip(args.clip, device=args.device).eval().requires_grad_(False)


@contextmanager
def staged_outputs(*paths):
    """Publish related files only after the run and all writes have succeeded."""
    directory = paths[0].parent
    directory.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=directory) as temp:
        staged = [Path(temp) / path.name for path in paths]
        yield staged
        for source, destination in zip(staged, paths):
            source.replace(destination)


class Evaluation:
    def __init__(self, args, clip, method, axis, *, manifest=None, config=None):
        self.device = args.device
        self.axis = axis
        self.info = dict(method=method, clip=args.clip, dataset=args.dataset, axis=axis)
        self.loader, split = evaluation_loader(args, clip.input_resolution, manifest)
        self.metrics = SemanticMetrics(clip, self.loader.dataset, self.device, args.enriched_prompt)
        self.output = Path(args.output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.log = self.output / "evaluation.log"
        self.log.write_text(f"{method} clip={args.clip} dataset={args.dataset}\n")
        settings = {**vars(args), **self.info, "input_resolution": clip.input_resolution,
                    "split": split or "val", **(config or {})}
        self.config = json.dumps(settings, indent=2, default=str) + "\n"

    @torch.no_grad()
    def run(self, predict):
        """predict(images) returns unnormalized [batch, embedding] vectors by point."""
        samples = 0
        with self.log.open("a") as log:
            for i, batch in enumerate(self.loader, 1):
                predictions = predict(batch["image"].to(self.device))
                self.metrics.update(predictions, batch)
                samples += len(batch["image"])
                if i == 1 or i % 20 == 0 or i == len(self.loader):
                    print(f"{self.axis}={list(predictions)} batch={i} samples={samples}",
                          file=log, flush=True)

    def finish(self, flops):
        samples = len(self.loader.sampler)
        if not flops or self.metrics.samples != dict.fromkeys(flops, samples):
            raise ValueError(f"Expected {samples} samples per FLOPS point, got {self.metrics.samples}")
        rows = [{self.axis: point, **counts, **self.metrics.summary(point)}
                for point, counts in flops.items()]
        summary = {**self.info, "samples": samples, "results": rows}
        with self.log.open("a") as log:
            for row in rows:
                print(json.dumps(row), file=log)
        with staged_outputs(self.output / "metrics.json", self.output / "config.json") as (metrics, config):
            metrics.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
            config.write_text(self.config)
        return summary
