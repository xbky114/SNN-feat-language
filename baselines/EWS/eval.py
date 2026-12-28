"""Evaluate a frozen CLIP with exponentially smoothed residual branches."""

from baselines.common.evaluation import Evaluation, load_clip, make_parser
from baselines.common.flops import count_full_flops
from .model import EWS


def main(argv=None):
    parser = make_parser(__doc__)
    parser.add_argument("--T", type=int, required=True, help="Number of recurrent steps")
    parser.add_argument("--alpha", type=float, default=0.9,
                        help="Weight of the previous state in every branch (default: 0.9)")
    args = parser.parse_args(argv)
    if args.T < 1:
        parser.error("--T must be positive")
    if not 0 < args.alpha < 1:
        parser.error("--alpha must be strictly between 0 and 1")

    clip = load_clip(args)
    model = EWS(clip, timesteps=args.T, alpha=args.alpha)
    evaluation = Evaluation(args, clip, "ews", "timestep", config={
        "state_dtype": "float32",
        "residual_branches": len(model.branches),
        "readout": "current",
    })
    # Every step includes the complete ANN forward. The project's dense FLOPS
    # convention excludes elementwise smoothing and RN50 attention pooling.
    step = count_full_flops(clip)
    evaluation.run(model)
    return evaluation.finish({
        t: {**step, "cumulative_flops_per_image": t * step["flops_per_image"]}
        for t in range(1, args.T + 1)
    })


if __name__ == "__main__":
    main()
