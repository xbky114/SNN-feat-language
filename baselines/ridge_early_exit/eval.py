"""Evaluate all fitted Ridge heads on the full validation or test set."""

from pathlib import Path

from baselines.common.evaluation import Evaluation, load_clip, make_parser
from baselines.common.flops import count_exit_flops
from .model import RidgeEarlyExit


def main(argv=None):
    parser = make_parser(__doc__)
    parser.add_argument("--heads", type=Path, required=True, help="Fitted Ridge checkpoint")
    args = parser.parse_args(argv)

    clip = load_clip(args)
    model = RidgeEarlyExit.load(args.heads, clip, args.dataset)
    config = {"ridge_lambda": model.ridge_lambda, "fit_samples": len(model.manifest["fit_ids"])}
    evaluation = Evaluation(args, clip, "ridge_early_exit", "block",
                            manifest=model.manifest, config=config)
    evaluation.run(model)
    return evaluation.finish(count_exit_flops(clip))


if __name__ == "__main__":
    main()
