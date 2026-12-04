"""Calibrate a detector backbone on one dataset and save its ECMT artifact."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from dataloader import DATASETS, build_calibration_loader
from detectors import DETECTORS, get_detector
from detectors.owlvit_visual import resolve_ann_precision
from to_snn import convert_visual, load_conversion_params
from to_snn.prototype import SNNArtifact


def save_conversion_result(result, output):
    """Save a single artifact or an artifact accompanied by optional info."""
    info = None
    if isinstance(result, (tuple, list)):
        if len(result) not in (1, 2):
            raise ValueError("conversion must return artifact or (artifact, info)")
        artifact = result[0]
        if len(result) == 2:
            info = result[1]
    else:
        artifact = result
    if not isinstance(artifact, SNNArtifact):
        raise TypeError("the first conversion output must be an SNNArtifact")
    # Validate info before writing either output; reject NaN/Inf JSON values.
    encoded = json.dumps(info, indent=2, allow_nan=False) if info is not None else None
    output = Path(output)
    info_path = output.with_suffix(".json")
    if encoded is not None and info_path == output:
        raise ValueError("artifact output must not use the .json suffix")
    output.parent.mkdir(parents=True, exist_ok=True)
    artifact.cpu().eval().save(output)
    print(f"saved {output.resolve()}")
    if encoded is not None:
        info_path.write_text(encoded + "\n", encoding="utf-8")
        print(f"saved {info_path.resolve()}")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True, choices=DATASETS)
    p.add_argument("--calibration-dir", "--data", dest="calibration_dir", required=True,
                   help="Directory containing this dataset's calibration images")
    p.add_argument("--detector", choices=DETECTORS, default="owlvit-base-patch16")
    p.add_argument("--meth", choices=["ECMT"], default="ECMT")
    p.add_argument("--params", required=True, help="ECMT parameters in YAML format")
    p.add_argument("--output", type=Path, help="Defaults to <dataset>_<detector>_ecmt.pt")
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--workers", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--precision", choices=("auto", "fp16", "fp32"), default="auto",
                   help="Source ANN precision. FP16 uses Flash calibration, FP16 stored "
                        "weights and FP32 SNN state. Auto selects it on supported CUDA devices.")
    args = p.parse_args()
    try:
        precision = resolve_ann_precision(args.precision, args.device)
    except ValueError as error:
        p.error(str(error))
    params = load_conversion_params(args.params, args.meth)
    model = get_detector(args.detector, device=args.device).eval()
    if precision == "fp16":
        model.enable_fp16_flash_attention()
    loader = build_calibration_loader(args.calibration_dir, model.preprocess,
                                      batch_size=args.batch_size, num_workers=args.workers)
    artifact, info = convert_visual(model, args.meth, params, loader)
    artifact.metadata.update(dataset=args.dataset, detector=args.detector)
    info.update(artifact.metadata, calibration_dir=str(Path(args.calibration_dir).resolve()))
    save_conversion_result((artifact, info), args.output or Path(f"{args.dataset}_{args.detector}_ecmt.pt"))


if __name__ == "__main__":
    main()
