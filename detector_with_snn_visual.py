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


def prepare_detector(detector, visual):
    """Match the conversion dtype before hashing the source detector."""
    compact = visual.metadata.get("source_precision") == "fp16"
    if compact:
        detector.half()
    verify_checkpoint(detector, visual)
    if compact and next(detector.parameters()).device.type == "cpu":
        # The CPU text tower needs FP32 kernels on older PyTorch versions.
        detector.float()


class DetectorWithSNNVisual(nn.Module):
    def __init__(self, detector, visual: SNNArtifact, coding: CODING):
        super().__init__()
        prepare_detector(detector, visual)
        self.detector = detector
        self.visual = visual
        self.coding = coding

    def visual_steps(self, images, timesteps):
        if timesteps < 1:
            raise ValueError("timesteps must be positive")
        self.visual.reset_state()
        features = None
        if self.visual.metadata.get("weight_precision") == "fp16":
            steps = self.visual.model.ecmt_steps(images, timesteps)
            head_dtype = next(self.detector.parameters()).dtype
            for t, spike in enumerate(steps, 1):
                features = self.coding.update(features, spike, t)
                yield features.half().to(head_dtype)
            return
        for t in range(1, timesteps + 1):
            features = self.coding.update(features, self.visual(images), t)
            yield features

    def encode_text(self, texts):
        return self.detector.encode_text(texts)

    def predict(self, features, text):
        return self.detector.predict(features, text)
