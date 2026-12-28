"""Apply and persist one affine readout for every complete visual block."""

import torch

from baselines.common.features import BlockFeatureExtractor
from baselines.common.splits import validate_manifest
from CLIPs import CLIPAdapter
from .solver import validate_penalty


def _architecture(extractor):
    clip = extractor.clip
    return {
        "clip": clip.backend_name if extractor.is_vit else "openai_rn50",
        "input_resolution": clip.input_resolution,
        "dimensions": list(extractor.dimensions.items()),
        "output_dim": extractor.output_dim,
    }


def _validate_sampling(manifest):
    if (type(manifest.get("seed")) is not int or type(manifest.get("samples")) is not int
            or manifest["samples"] < len(manifest["fit_ids"])):
        raise ValueError("Invalid Ridge manifest seed or sample limit")
    fraction = manifest.get("holdout_fraction")
    if manifest["fit_split"] == "val":
        if not isinstance(fraction, float) or not 0 < fraction < 1:
            raise ValueError("Invalid Ridge holdout fraction")
    elif fraction is not None:
        raise ValueError("Independent Ridge training split cannot have a holdout fraction")


def _parameter(tensor, shape, device, block):
    if (not isinstance(tensor, torch.Tensor) or tensor.shape != shape
            or not tensor.is_floating_point()):
        raise ValueError(f"Expected floating Ridge parameter {shape} at block {block}")
    value = tensor.to(dtype=torch.float32)
    if not torch.isfinite(value).all():
        raise ValueError(f"Non-finite Ridge parameter at block {block}")
    return value.to(device)


class RidgeEarlyExit:
    def __init__(self, clip: CLIPAdapter, heads, *, manifest: dict, ridge_lambda: float):
        validate_penalty(ridge_lambda)
        _validate_sampling(manifest)
        self.extractor = BlockFeatureExtractor(clip)
        dims = self.extractor.dimensions
        output = self.extractor.output_dim
        self.manifest = manifest
        self.ridge_lambda = ridge_lambda
        if not isinstance(heads, dict) or list(heads) != list(dims):
            raise ValueError(f"Expected ordered Ridge blocks {list(dims)}")
        device = next(clip.visual.parameters()).device
        self.heads = {}
        for i, width in dims.items():
            if not isinstance(heads[i], tuple) or len(heads[i]) != 2:
                raise ValueError(f"Expected Ridge weight and bias at block {i}")
            weight, bias = heads[i]
            self.heads[i] = (_parameter(weight, (width, output), device, i),
                             _parameter(bias, (output,), device, i))

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> dict[int, torch.Tensor]:
        features = self.extractor(images)
        return {i: torch.addmm(bias, features[i].float(), weight)
                for i, (weight, bias) in self.heads.items()}

    def save(self, path):
        torch.save({
            **_architecture(self.extractor),
            "fit_samples": len(self.manifest["fit_ids"]),
            "manifest": self.manifest,
            "ridge_lambda": self.ridge_lambda,
            "heads": self.heads,
        }, path)

    @classmethod
    def load(cls, path, clip: CLIPAdapter, dataset: str):
        saved = torch.load(path, map_location="cpu", weights_only=True)
        if not isinstance(saved, dict):
            raise ValueError("Expected a Ridge checkpoint dictionary")
        for key, expected in _architecture(BlockFeatureExtractor(clip)).items():
            if saved.get(key) != expected:
                raise ValueError(f"Ridge checkpoint mismatch: expected {key}={expected}")
        manifest = saved.get("manifest")
        validate_manifest(manifest, dataset)
        if type(saved.get("fit_samples")) is not int or saved["fit_samples"] != len(manifest["fit_ids"]):
            raise ValueError("Ridge fit sample count does not match the manifest")
        return cls(clip, saved.get("heads"), manifest=manifest,
                   ridge_lambda=saved.get("ridge_lambda"))
