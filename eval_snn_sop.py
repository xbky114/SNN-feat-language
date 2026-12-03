"""Measure detection backbone FLOPs and SOP per timestep on a sample of evaluation images."""
import argparse
import json
from pathlib import Path

import torch

from dataloader import DATASETS, build_dataloader
from detectors import DETECTORS, get_detector
from detector_with_snn_visual import verify_checkpoint
from evaluation_log import evaluation_log
from op_count import SNNOpsCounter
from to_snn.prototype import SNNArtifact


@torch.no_grad()
def evaluate(visual, loader, device, timesteps, n_sop=512, print_interval=20, log=None):
    if min(timesteps, n_sop, print_interval) < 1:
        raise ValueError("timesteps, n_sop and print_interval must be positive")

    counter = SNNOpsCounter(visual)
    samples = 0
    for batch_no, batch in enumerate(loader, 1):
        images = batch["image"][:n_sop - samples].to(device)
        visual.reset_state()
        for timestep in range(1, timesteps + 1):
            with counter.step(timestep):
                visual(images)

        samples += images.shape[0]
        if log is not None and (batch_no == 1 or batch_no % print_interval == 0 or samples == n_sop):
            print(f"batch={batch_no} samples={samples}/{n_sop}", file=log, flush=True)
        if samples == n_sop:
            break

    if samples == 0:
        raise ValueError("cannot measure operations on an empty dataset")
    per_timestep = [
        {"timestep": timestep, **counts}
        for timestep, counts in enumerate(counter.per_timestep(samples), 1)
    ]
    return {"sop_samples": samples, "timesteps": timesteps, "per_timestep": per_timestep}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=DATASETS)
    parser.add_argument("--data", required=True)
    parser.add_argument("--detector", choices=DETECTORS, default="owlvit-base-patch16")
    parser.add_argument("--snn", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--T", type=int, required=True)
    parser.add_argument("--n-sop", type=int, default=512)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--print-interval", type=int, default=20)
    args = parser.parse_args()
    if min(args.T, args.n_sop, args.print_interval) < 1:
        parser.error("--T, --n-sop and --print-interval must be positive")

    with evaluation_log(args.output_dir, "sop.log", args) as log:
        visual = SNNArtifact.load(args.snn, map_location=args.device)
        for key in ("dataset", "detector"):
            if visual.metadata.get(key) != getattr(args, key):
                parser.error(f"SNN artifact {key} differs from the selected {key}")
        detector = get_detector(args.detector, device="cpu")
        verify_checkpoint(detector, visual)
        loader = build_dataloader(args.dataset, args.data, detector.preprocess,
                                  batch_size=args.batch_size, num_workers=args.workers)
        del detector

        summary = evaluate(visual, loader, args.device, args.T, args.n_sop,
                           args.print_interval, log)
        summary.update(dataset=args.dataset, detector=args.detector)
        (args.output_dir / "sop.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"sop_samples={summary['sop_samples']} timesteps={args.T}", file=log)


if __name__ == "__main__":
    main()
