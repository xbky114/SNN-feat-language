"""Apply the original ViT readout to each complete block's CLS token."""
import torch

from baselines.common.features import BlockFeatureExtractor
from CLIPs import CLIPAdapter


class DirectEarlyExit:
    def __init__(self, clip: CLIPAdapter):
        self.extractor = BlockFeatureExtractor(clip)
        if not self.extractor.is_vit:
            raise ValueError("Direct Early Exit requires openai_vit_L_14")
        self.visual = clip.visual

    @torch.no_grad()
    def __call__(self, images: torch.Tensor) -> dict[int, torch.Tensor]:
        features = self.extractor(images)
        return {index: self.visual.ln_post(cls) @ self.visual.proj
                for index, cls in features.items()}
