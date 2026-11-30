"""Fine-tune the aligned visual SNN using frozen ANN CLIP text and image targets."""
from .runner import load_stage_data, parser, run


def args(argv=None):
    return parser('finetune').parse_args(argv)


def main(options):
    return run(options, 'finetune')


if __name__ == '__main__':
    main(args())
