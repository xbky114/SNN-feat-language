"""Evaluate a mean-rate visual SNN checkpoint on ImageNet validation or CUB test images."""
from vision.alignment_ft.runner import evaluate, load_stage_data, parser, run


def args(argv=None):
    return parser('evaluate').parse_args(argv)


def main(options):
    return run(options, 'evaluate')


if __name__ == '__main__':
    main(args())
