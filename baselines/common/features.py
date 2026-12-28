"""One-pass features at the end of each complete visual block."""
from contextlib import ExitStack
from itertools import chain

import torch

from CLIPs import CLIPAdapter
from CLIPs.openai_rn50 import OpenAIRN50Adapter


class BlockFeatureExtractor:
    """Collect one vector per image and block, optionally with the ANN target."""

    def __init__(self, clip: CLIPAdapter):
        self.clip = clip
        visual = clip.model.visual
        self.output_dim = visual.output_dim
        self.is_vit = getattr(clip, "backend_name", None) == "openai_vit_L_14"
        if self.is_vit:
            self.blocks = dict(enumerate(visual.transformer.resblocks, 1))
            self.dimensions = dict.fromkeys(self.blocks, visual.proj.shape[0])
        elif isinstance(clip, OpenAIRN50Adapter):
            blocks = chain(visual.layer1, visual.layer2, visual.layer3, visual.layer4)
            self.blocks = dict(enumerate(blocks, 1))
            self.dimensions = {i: b.conv3.out_channels for i, b in self.blocks.items()}
        else:
            raise ValueError("expected openai_vit_L_14 or openai_rn50")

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
