"""Convert a frozen CLIP visual tower to a continuous-state cascade at inference."""
from contextlib import ExitStack

import torch

from CLIPs import CLIPAdapter
from baselines.common.features import BlockFeatureExtractor


class EWS:
    """Read out the current CLIP image embedding at each step, starting from rest."""

    def __init__(self, clip: CLIPAdapter, timesteps: int, alpha: float = 0.9):
        if type(timesteps) is not int or timesteps < 1:
            raise ValueError("timesteps must be a positive integer")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be strictly between 0 and 1")
        blocks = BlockFeatureExtractor(clip)
        self.clip = clip.eval().requires_grad_(False)
        self.timesteps = timesteps
        self.alpha = alpha
        self.branches = []
        for block in blocks.blocks.values():
            if blocks.is_vit:
                self.branches.extend((block.attn, block.mlp))
            else:
                self.branches.append(block.bn3)

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> dict[int, torch.Tensor]:
        # One state per residual branch, scoped to this batch only.
        states = {}

        def smooth(module, inputs, output):
            # Attention returns (features, weights). Leave the weights alone.
            value = output[0] if isinstance(output, tuple) else output
            if module not in states:
                states[module] = torch.zeros_like(value, dtype=torch.float32)
            state = states[module]
            # h[t] = alpha * h[t-1] + (1 - alpha) * F(x[t])
            state.lerp_(value.float(), 1.0 - self.alpha)
            # RN50 adds its shortcut in-place. Never expose the state as that buffer.
            value = state.to(dtype=value.dtype, copy=True)
            return (value, *output[1:]) if isinstance(output, tuple) else value

        with ExitStack() as hooks:
            for branch in self.branches:
                hooks.enter_context(branch.register_forward_hook(smooth))
            return {t: self.clip.encode_image(images) for t in range(1, self.timesteps + 1)}
