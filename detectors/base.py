from abc import ABC, abstractmethod

from torch import nn


class DetectorAdapter(nn.Module, ABC):
    """Evaluation contract shared by ANN and temporally converted detectors."""

    visual: nn.Module

    def visual_steps(self, images, timesteps=1):
        """Yield the dense features available after each readout."""
        if timesteps != 1:
            raise ValueError("ANN evaluation requires timesteps=1")
        yield self.visual(images)

    @abstractmethod
    def checkpoint_fingerprint(self):
        """Identify the ANN weights and settings paired with a visual artifact."""

    @abstractmethod
    def conversion_plan(self):
        """Enumerate ECMT targets inside the visual tower."""

    @abstractmethod
    def encode_text(self, texts):
        """Return one unnormalized, projected text embedding per string."""

    @abstractmethod
    def predict(self, dense_features, text):
        """Return padded cxcywh boxes, projected regions, and logits in patch order."""
