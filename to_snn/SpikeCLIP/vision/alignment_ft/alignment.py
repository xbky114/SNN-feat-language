"""Align the T=8 visual SNN to a frozen pretrained ANN CLIP teacher."""
from .runner import load_stage_data, parser, run


def args(argv=None):
    return parser('alignment').parse_args(argv)


def main(options):
    return run(options, 'alignment')


if __name__ == '__main__':
    main(args())
