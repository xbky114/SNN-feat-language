"""Evaluate a dataset-calibrated ECMT backbone with the ANN detector heads.

Report per-level mAP50 and GT-box Acc, class-agnostic ABO and R50, and semantic metrics at each timestep.
"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.multiprocessing as mp

from detection_metrics import DetectionMetrics
from detector_with_snn_visual import DetectorWithSNNVisual
from eval_ann import evaluate_prompts, evaluation_parser, load_experiment, prompt_outputs, save_metrics
from to_snn import load_artifact
from to_snn.coding import differential_coding, rate_coding

CODINGS = {"rate_coding": rate_coding, "differential_coding": differential_coding}


def _evaluate(args, logs, *, rank=None, shard_dir=None):
    visual = load_artifact(args.snn, map_location=args.device)
    for key in ("dataset", "detector"):
        if visual.metadata.get(key) != getattr(args, key):
            raise ValueError(f"SNN artifact {key} is {visual.metadata.get(key)!r}, expected {getattr(args, key)!r}")
    partition = {} if rank is None else {"rank": rank, "world_size": len(args.devices)}
    detector, loader = load_experiment(args, **partition)
    model = DetectorWithSNNVisual(detector, visual, CODINGS[args.coding]).eval()
    precision = {key: visual.metadata.get(key, "fp32") for key in ("weight_precision", "state_precision")}
    results = evaluate_prompts(model, loader, args.device, args.prompts, args.T, args.print_interval,
                               logs, nms_iou=args.nms_iou, shard_dir=shard_dir)
    if rank == 0:
        categories = {level: list(names) for level, names in loader.dataset.categories.items()}
        (shard_dir / "run.json").write_text(json.dumps({"categories": categories, "precision": precision}))
    return results, precision


def _run_shard(rank, args, scratch):
    gpu = args.devices[rank]
    torch.cuda.set_device(gpu)
    args.device = f"cuda:{gpu}"
    shard_dir = scratch / str(rank)
    shard_dir.mkdir()
    with prompt_outputs(args, log_filename=f"evaluation.gpu{gpu}.log") as (_, logs):
        _evaluate(args, logs, rank=rank, shard_dir=shard_dir)


def _evaluate_multi_gpu(args, logs):
    with TemporaryDirectory(prefix=".eval-snn-", dir=args.output_dir) as tmp:
        scratch = Path(tmp)
        for log in logs.values():
            print(f"devices={args.devices} batch_size_per_gpu={args.batch_size} "
                  "progress=evaluation.gpu<ID>.log", file=log, flush=True)
        mp.spawn(_run_shard, args=(args, scratch), nprocs=len(args.devices))
        run = json.loads((scratch / "0" / "run.json").read_text())
        results = {}
        for prompt, log in logs.items():
            print(f"merging GT statistics and computing global mAP50 timesteps={args.T}", file=log, flush=True)
            results[prompt] = []
            for step in range(1, args.T + 1):
                paths = [scratch / str(rank) / f"{prompt}-{step}.sqlite" for rank in range(len(args.devices))]
                results[prompt].append(DetectionMetrics.compute_shards(run["categories"], paths))
                for path in paths:
                    path.unlink()
        return results, run["precision"]


def main():
    parser = evaluation_parser(__doc__, single_prompt_alias=False, multi_gpu=True)
    parser.add_argument("--snn", required=True, help="Visual artifact produced by get_snn")
    parser.add_argument("--T", type=int, required=True, help="Number of SNN readouts")
    parser.add_argument("--coding", choices=CODINGS, default="rate_coding")
    parser.add_argument("--max-samples", type=int, default=None,
                        help="Global sample count rounded up to the next batch boundary "
                             "before splitting across GPUs (default: full dataset)")
    args = parser.parse_args()
    if args.T < 1:
        parser.error("--T must be positive")
    if args.max_samples is not None and args.max_samples < 1:
        parser.error("--max-samples must be positive")
    if args.device is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.devices:
        if len(set(args.devices)) != len(args.devices):
            parser.error("--devices must contain distinct CUDA device indices")
        count = torch.cuda.device_count()
        if any(gpu < 0 or gpu >= count for gpu in args.devices):
            parser.error(f"--devices contains an unavailable CUDA device ({count} visible)")
        if len(args.devices) == 1:
            args.device = f"cuda:{args.devices[0]}"
    with prompt_outputs(args) as (outputs, logs):
        if args.devices and len(args.devices) > 1:
            results, precision = _evaluate_multi_gpu(args, logs)
        else:
            try:
                results, precision = _evaluate(args, logs)
            except ValueError as error:
                parser.error(str(error))
        for prompt, readouts in results.items():
            steps = [{"timestep": t, **result} for t, result in enumerate(readouts, 1)]
            save_metrics(outputs[prompt], {"model": "SNN", "snn": args.snn, "coding": args.coding,
                                          **precision,
                                          "timesteps": args.T, "per_timestep": steps,
                                          "final": steps[-1]}, logs[prompt])


if __name__ == "__main__":
    main()
