"""Evaluate a dataset-calibrated ECMT backbone with the ANN detector heads."""

from detector_with_snn_visual import DetectorWithSNNVisual
from eval_ann import evaluate_prompts, evaluation_parser, load_experiment, prompt_outputs, save_metrics
from to_snn import load_artifact
from to_snn.coding import differential_coding, rate_coding

CODINGS = {"rate_coding": rate_coding, "differential_coding": differential_coding}


def main():
    parser = evaluation_parser(__doc__, single_prompt_alias=False)
    parser.add_argument("--snn", required=True, help="Visual artifact produced by get_snn")
    parser.add_argument("--T", type=int, required=True, help="Number of SNN readouts")
    parser.add_argument("--coding", choices=CODINGS, default="rate_coding")
    args = parser.parse_args()
    if args.T < 1:
        parser.error("--T must be positive")
    with prompt_outputs(args) as (outputs, logs):
        visual = load_artifact(args.snn, map_location=args.device)
        for key in ("dataset", "detector"):
            if visual.metadata.get(key) != getattr(args, key):
                parser.error(f"SNN artifact {key} is {visual.metadata.get(key)!r}, expected {getattr(args, key)!r}")
        detector, loader = load_experiment(args)
        model = DetectorWithSNNVisual(detector, visual, CODINGS[args.coding]).eval()
        results = evaluate_prompts(model, loader, args.device, args.prompts, args.T, args.print_interval,
                                   logs, nms_iou=args.nms_iou)
        for prompt, readouts in results.items():
            steps = [{"timestep": t, **result} for t, result in enumerate(readouts, 1)]
            save_metrics(outputs[prompt], {"model": "SNN", "snn": args.snn, "coding": args.coding,
                                          "weight_precision": visual.metadata.get("weight_precision", "fp32"),
                                          "state_precision": visual.metadata.get("state_precision", "fp32"),
                                          "timesteps": args.T, "per_timestep": steps,
                                          "final": steps[-1]}, logs[prompt])


if __name__ == "__main__":
    main()
