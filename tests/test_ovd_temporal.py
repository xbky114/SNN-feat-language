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


class Detector(nn.Identity):
    def checkpoint_fingerprint(self):
        return "counter-test"


def test_prefix_readout_resets_for_each_batch():
    detector = Detector()
    artifact = SNNArtifact(Counter(), metadata={"checkpoint_sha256": detector.checkpoint_fingerprint()})
    snn = DetectorWithSNNVisual(detector, artifact, rate_coding)
    for image in (torch.tensor([2.0]), torch.tensor([4.0])):
        first, second = snn.visual_steps(image, timesteps=2)
        torch.testing.assert_close(first, image)
        torch.testing.assert_close(second, 1.5 * image)
