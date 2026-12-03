"""Run the detector's ANN heads on each decoded ECMT backbone output."""

from torch import nn

from to_snn.coding import CODING
from to_snn.prototype import SNNArtifact


def verify_checkpoint(detector, visual):
    expected = visual.metadata.get("checkpoint_sha256")
    if not expected:
        raise ValueError("SNN artifact lacks a checkpoint fingerprint. Recreate it with get_snn.py.")
    if detector.checkpoint_fingerprint() != expected:
        raise ValueError("Detector checkpoint differs from the one used to convert this SNN artifact.")


class DetectorWithSNNVisual(nn.Module):
    def __init__(self, detector, visual: SNNArtifact, coding: CODING):
        super().__init__()
        verify_checkpoint(detector, visual)
        self.detector = detector
        self.visual = visual
        self.coding = coding

    def visual_steps(self, images, timesteps):
        if timesteps < 1:
            raise ValueError("timesteps must be positive")
        self.visual.reset_state()
        features = None
        for t in range(1, timesteps + 1):
            features = self.coding.update(features, self.visual(images), t)
            yield features

    def encode_text(self, texts):
        return self.detector.encode_text(texts)

    def predict(self, features, text):
        return self.detector.predict(features, text)
