"""Count ANN detection backbone FLOPs for one image."""
import argparse
import json
from pathlib import Path

import torch

from detectors import DETECTORS, get_detector
from evaluation_log import evaluation_log
from op_count import count_ann_flops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--detector", choices=DETECTORS, default="owlvit-base-patch16")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, help="Defaults to results/<detector>_ann")
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = Path("results") / f"{args.detector}_ann"
    with evaluation_log(args.output_dir, "flops.log", args) as log:
        detector = get_detector(args.detector, device=args.device)
        size = detector.preprocess.size
        image = torch.zeros(1, 3, size, size, device=args.device)
        print(f"counting FLOPs samples=1 image_size={size}", file=log, flush=True)
        flops = count_ann_flops(detector.visual.eval(), image)
        summary = {"detector": args.detector, "image_size": size, "flops_per_image": flops}
        (args.output_dir / "flops.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        print(json.dumps(summary), file=log)
    print(flops)


if __name__ == "__main__":
    main()
