"""One-pass features at the end of each complete visual block."""
from contextlib import ExitStack
from itertools import chain

import torch

from CLIPs import CLIPAdapter


def supported_backends(*, vit_only=False):
    vit = ("openai_vit_L_14",)
    return vit if vit_only else ("openai_rn50", *vit)


class BlockFeatureExtractor:
    """Collect one vector per image and block, optionally with the ANN target."""

    def __init__(self, clip: CLIPAdapter, *, vit_only=False):
        choices = supported_backends(vit_only=vit_only)
        if getattr(clip, "backend_name", None) not in choices:
            raise ValueError(f"Expected {' or '.join(choices)}")
        self.clip = clip
        visual = clip.model.visual
        self.output_dim = visual.output_dim
        self.is_vit = clip.pool is None
        if self.is_vit:
            self.blocks = dict(enumerate(visual.transformer.resblocks, 1))
            self.dimensions = dict.fromkeys(self.blocks, visual.proj.shape[0])
            self.head_flops = visual.proj.numel()
        else:
            blocks = chain(visual.layer1, visual.layer2, visual.layer3, visual.layer4)
            self.blocks = dict(enumerate(blocks, 1))
            self.dimensions = {i: b.conv3.out_channels for i, b in self.blocks.items()}
            self.head_flops = 0  # ANN cost excludes separate attention pooling.

    @torch.no_grad()
    def __call__(self, images: torch.Tensor, *, return_target: bool = False):
        features = {}
        with ExitStack() as hooks:
            for index, block in self.blocks.items():
                def collect(module, inputs, output, index=index):
                    # LND layout. A view would retain every patch of every block.
                    features[index] = output[0].clone() if self.is_vit else output.mean((-2, -1))

                hooks.enter_context(block.register_forward_hook(collect))
            if return_target:
                return features, self.clip.encode_image(images)
            # RN50's visual adapter ends before the unneeded attention pool.
            self.clip.visual(images.to(dtype=self.clip.dtype))
        return features
