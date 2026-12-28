"""Fit one Ridge readout per block to the unnormalized CLIP image embedding."""

from pathlib import Path

from baselines.common.evaluation import load_clip, make_parser, staged_outputs
from baselines.common.features import BlockFeatureExtractor
from baselines.common.splits import fit_loader
from .model import RidgeEarlyExit
from .solver import RidgeSolver, validate_penalty


def main(argv=None):
    parser = make_parser(__doc__, fit=True)
    parser.add_argument("--output", type=Path, required=True,
                        help="Save fitted heads here and the split alongside as *.split.json")
    parser.add_argument("--samples", type=int, default=8192,
                        help="Maximum training images to sample (default: %(default)s)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Seed for training-set sampling (default: %(default)s)")
    parser.add_argument("--ridge-lambda", type=float, default=1.0,
                        help="Positive finite weight penalty (default: %(default)s)")
    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error("--samples must be positive")
    try:
        validate_penalty(args.ridge_lambda)
    except ValueError as exc:
        parser.error(str(exc))

    clip = load_clip(args)
    split = args.output.with_suffix(".split.json")
    with staged_outputs(args.output, split) as (checkpoint, manifest_path):
        loader, manifest = fit_loader(args, clip.input_resolution, manifest_path=manifest_path)
        extractor = BlockFeatureExtractor(clip)
        solver = RidgeSolver(extractor.dimensions, extractor.output_dim, args.ridge_lambda, args.device)
        for batch in loader:
            features, target = extractor(batch["image"].to(args.device), return_target=True)
            solver.update(features, target)
        if solver.count != len(manifest["fit_ids"]):
            raise ValueError("Ridge sample count differs from the fit manifest")
        model = RidgeEarlyExit(clip, solver.solve(), manifest=manifest, ridge_lambda=args.ridge_lambda)
        model.save(checkpoint)


if __name__ == "__main__":
    main()
