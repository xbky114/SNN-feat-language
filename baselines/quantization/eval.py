"""Evaluate original CLIP and one independent pass per visual weight precision."""

from baselines.common.evaluation import Evaluation, load_clip, make_parser
from baselines.common.flops import count_full_flops
from .quantizer import SUPPORTED_BITS, quantization_config, quantized_visual


def main():
    parser = make_parser(__doc__)
    parser.add_argument("--bits", nargs="+", type=int, choices=SUPPORTED_BITS, metavar="N",
                        default=[2, 3, 4, 5, 6, 7, 8, 16],
                        help="Distinct integer widths from 2 to 32 (default: %(default)s)")
    args = parser.parse_args()
    if len(set(args.bits)) != len(args.bits):
        parser.error("--bits requires distinct widths")

    clip = load_clip(args)
    points = ["original", *args.bits]
    config = {"quantization": quantization_config(points)}
    evaluation = Evaluation(args, clip, "quantization", "bits", config=config)
    counts = count_full_flops(clip)
    for bits in points:
        with quantized_visual(clip, bits):
            evaluation.run(lambda images, point=bits: {point: clip.encode_image(images)})
    evaluation.finish(dict.fromkeys(points, counts))


if __name__ == "__main__":
    main()
