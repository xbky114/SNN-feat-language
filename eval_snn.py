"""Evaluate a dataset-calibrated ECMT backbone with the ANN detector heads."""

from detector_with_snn_visual import DetectorWithSNNVisual
from eval_ann import evaluate, evaluation_parser, load_experiment, save_metrics
from evaluation_log import evaluation_log
from to_snn import load_artifact
from to_snn.coding import differential_coding, rate_coding

CODINGS = {"rate_coding": rate_coding, "differential_coding": differential_coding}


def main():
    parser = evaluation_parser(__doc__)
    parser.add_argument("--snn", required=True, help="Visual artifact produced by get_snn")
    parser.add_argument("--T", type=int, required=True, help="Number of SNN readouts")
    parser.add_argument("--coding", choices=CODINGS, default="rate_coding")
    args = parser.parse_args()
    if args.T < 1:
        parser.error("--T must be positive")
    with evaluation_log(args.output_dir, "evaluation.log", args) as log:
        visual = load_artifact(args.snn, map_location=args.device)
        for key in ("dataset", "detector"):
            if visual.metadata.get(key) != getattr(args, key):
                parser.error(f"SNN artifact {key} is {visual.metadata.get(key)!r}, expected {getattr(args, key)!r}")
        detector, loader = load_experiment(args)
        model = DetectorWithSNNVisual(detector, visual, CODINGS[args.coding]).eval()
        results = evaluate(model, loader, args.device, args.prompt, args.T, args.print_interval, log,
                           nms_iou=args.nms_iou)
        steps = [{"timestep": t, **result} for t, result in enumerate(results, 1)]
        save_metrics(args, {"model": "SNN", "snn": args.snn, "coding": args.coding,
                            "timesteps": args.T, "per_timestep": steps, "final": steps[-1]}, log)


if __name__ == "__main__":
    main()
