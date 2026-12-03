"""Measure dense visual FLOPs for one image and save the count to flops.json."""
import argparse
import json
from pathlib import Path

import torch

from CLIPs import get_clip
from op_count import count_ann_flops


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clip", required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, help="Defaults to results/<clip>_ann")
    args = parser.parse_args()
    adapter = get_clip(args.clip, device=args.device)
    image = torch.zeros(1, 3, adapter.input_resolution, adapter.input_resolution,
                        dtype=adapter.dtype, device=args.device)
    flops = count_ann_flops(adapter.visual.eval(), image)
    summary = {"clip": args.clip, "image_size": adapter.input_resolution, "flops_per_image": flops}
    output_dir = args.output_dir or Path("results") / f"{args.clip}_ann"
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "flops.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(flops)


if __name__ == "__main__":
    main()
