"""Evaluate all ViT-L/14 block exits with the frozen CLIP readout."""
from baselines.common.evaluation import Evaluation, load_clip, make_parser
from baselines.common.flops import count_exit_flops
from .model import DirectEarlyExit


def main(argv=None):
    args = make_parser(__doc__, vit_only=True).parse_args(argv)
    clip = load_clip(args)
    evaluation = Evaluation(args, clip, "direct_early_exit", "block")
    evaluation.run(DirectEarlyExit(clip))
    return evaluation.finish(count_exit_flops(clip))


if __name__ == "__main__":
    main()
