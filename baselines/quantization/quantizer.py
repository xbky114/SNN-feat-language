"""Symmetric fake quantization of CLIP visual parameters."""
from contextlib import contextmanager

import torch
from torch import nn

SUPPORTED_BITS = range(2, 33)


def _grid(bits):
    if not isinstance(bits, int) or bits not in SUPPORTED_BITS:
        raise ValueError("Expected a bit width between 2 and 32 or original")
    # Beyond 24 magnitude bits, float32 cannot represent every integer code.
    return 2 ** (bits - 1) - 1, torch.float32 if bits <= 25 else torch.float64


def quantization_config(points):
    """Describe the common policy and the signed grid used at each point."""
    settings = []
    for bits in points:
        if bits == "original":
            settings.append({"bits": bits, "scheme": "unmodified"})
        else:
            limit, dtype = _grid(bits)
            settings.append({"bits": bits, "scheme": "symmetric",
                             "integer_range": [-limit, limit], "compute_dtype": str(dtype)})
    return {
        "points": settings,
        "scope": "all visual parameters including attention pooling",
        "unchanged": ["buffers", "activations", "text encoder", "logit_scale"],
        "dequantize_to": "original parameter dtype",
        "rounding": "nearest, ties to even",
        "scale": "absmax / positive integer limit, or 1 for all zeros",
        "scales": {
            "convolution": "per output channel",
            "linear": "per output channel",
            "attention projections including fused QKV": "per output channel",
            "visual.proj": "per column",
            "positional_embedding": "per token",
            "class_embedding": "per tensor",
            "normalization": "per tensor",
            "bias": "per tensor",
        },
    }


def _quantize(name, weight, limit, dtype):
    values = weight.to(dtype=dtype)
    if weight.ndim == 1:
        reduce_dims = None  # One scale for an entire bias, norm or class embedding.
    elif name == "visual.proj":
        reduce_dims = (0,)  # ViT computes x @ proj, with output channels last.
    else:
        # Convolution, linear, fused QKV and positional embeddings store rows first.
        reduce_dims = tuple(range(1, weight.ndim))
    scale = values.abs().amax(dim=reduce_dims, keepdim=True) / limit
    scale.masked_fill_(scale == 0, 1)
    return (values / scale).round_().clamp_(-limit, limit).mul_(scale)


@contextmanager
def quantized_visual(clip, bits):
    """Temporarily fake-quantize the entire visual encoder, including attention pooling."""
    if bits == "original":
        yield
        return

    limit, dtype = _grid(bits)
    modules = nn.ModuleDict({"visual": clip.visual})
    if clip.pool is not None:
        modules["pool"] = clip.pool

    originals = {}
    try:
        with torch.no_grad():
            for name, weight in modules.named_parameters():
                originals[weight] = weight.clone()
                weight.copy_(_quantize(name, weight, limit, dtype))
        yield
    finally:
        with torch.no_grad():
            for weight, original in originals.items():
                weight.copy_(original)
