"""Single-image FLOPS for ANN baselines, counting one per scalar multiply-add."""
import torch

from CLIPs import CLIPAdapter
from op_count import count_ann_flops
from .features import BlockFeatureExtractor


def _image(clip):
    size = clip.input_resolution
    device = next(clip.visual.parameters()).device
    return torch.zeros(1, 3, size, size, device=device, dtype=clip.dtype)


def _counts(backbone, head):
    return {"backbone_flops": backbone, "head_flops": head, "flops_per_image": backbone + head}


def count_full_flops(clip: CLIPAdapter) -> dict[str, int]:
    """Use eval_ann_flops' visual tower, which excludes RN50 attention pooling."""
    extractor = BlockFeatureExtractor(clip)
    total = count_ann_flops(clip.visual.eval(), _image(clip))
    head = clip.visual.proj.numel() if extractor.is_vit else 0
    return _counts(total - head, head)


def count_exit_flops(clip: CLIPAdapter) -> dict[int, dict[str, int]]:
    """Measure all backbone prefixes in one pass. Add just the current readout."""
    extractor = BlockFeatureExtractor(clip)
    totals = dict.fromkeys(extractor.blocks.values(), 0)
    count_ann_flops(clip.visual.eval(), _image(clip), block_totals=totals)
    return {
        index: _counts(totals[block], extractor.dimensions[index] * extractor.output_dim)
        for index, block in extractor.blocks.items()
    }
