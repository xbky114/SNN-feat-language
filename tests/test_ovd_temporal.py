import torch
from torch import nn

from detector_with_snn_visual import DetectorWithSNNVisual
from to_snn.coding import rate_coding
from to_snn.prototype import SNNArtifact


class Counter(nn.Module):
    def reset_state(self):
        self.step = 0

    def forward(self, image):
        self.step += 1
        return image * self.step


def test_prefix_readout_resets_for_each_batch():
    snn = DetectorWithSNNVisual(nn.Identity(), SNNArtifact(Counter()), rate_coding)
    for image in (torch.tensor([2.0]), torch.tensor([4.0])):
        first, second = snn.visual_steps(image, timesteps=2)
        torch.testing.assert_close(first, image)
        torch.testing.assert_close(second, 1.5 * image)
