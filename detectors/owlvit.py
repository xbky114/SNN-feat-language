"""OWL-ViT v1 in PyTorch, with the Scenic detection evaluation transform."""

import numpy as np
import torch
from torch.nn import functional as F

from .base import DetectorAdapter
from .owlvit_visual import DenseVision


DEFAULT_CHECKPOINT = "google/owlvit-base-patch16"
DEFAULT_REVISION = "4b420debb9c806fc4caf9ecc8efb72208c0db892"


class ScenicPreprocess:
    """Resize with TF's half-pixel bilinear convention, pad bottom/right, normalize."""

    def __init__(self, size):
        self.size = size
        self.mean = torch.tensor([0.48145466, 0.4578275, 0.40821073])[:, None, None]
        self.std = torch.tensor([0.26862954, 0.26130258, 0.27577711])[:, None, None]

    def resized_size(self, width, height):
        ratio = np.float32(max(width, height)) / np.float32(self.size)
        fitted = np.minimum(np.array([width, height], np.float32) / ratio, self.size)
        return tuple(max(1, int(length)) for length in fitted)

    def __call__(self, image):
        width, height = self.resized_size(*image.size)
        rgb = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1).float() * (1 / 255)
        resized = F.interpolate(rgb[None], size=(height, width), mode="bilinear", align_corners=False)[0]
        padded = F.pad(resized, (0, self.size - width, 0, self.size - height))
        return (padded - self.mean) / self.std


class OwlViTDetector(DetectorAdapter):
    def __init__(self, model, tokenizer):
        super().__init__()
        config = model.config
        self.visual = DenseVision(model.owlvit.vision_model)
        self.preprocess = ScenicPreprocess(config.vision_config.image_size)
        self.text_model = model.owlvit.text_model
        self.text_projection = model.owlvit.text_projection
        self.tokenizer = tokenizer
        self.context_length = config.text_config.max_position_embeddings
        self.merge_norm = model.layer_norm
        self.class_head = model.class_head
        self.box_head = model.box_head
        # The original Flax merged_class_token LayerNorm uses its 1e-6
        # default, and the box MLP uses the tanh approximation of GELU.
        self.merge_norm.eps = 1e-6
        self.box_head.gelu.approximate = "tanh"
        grid = config.vision_config.image_size // config.vision_config.patch_size
        self.register_buffer("box_bias", model.compute_box_bias(torch.empty(1, grid, grid, 1)))

    def conversion_plan(self):
        return self.visual.conversion_plan()

    def encode_text(self, texts):
        # Scenic keeps the first context_length tokens, including BOS. Long
        # queries may lose EOS. CLIP pools at the highest surviving token ID.
        ids = self.tokenizer(texts, truncation=False, verbose=False)["input_ids"]
        device = self.text_projection.weight.device
        rows = [(row + [0] * self.context_length)[:self.context_length] for row in ids]
        tokens = torch.tensor(rows, dtype=torch.long, device=device)
        pooled = self.text_model(input_ids=tokens, attention_mask=tokens.ne(0)).pooler_output
        return self.text_projection(pooled)

    def predict(self, dense_features, text):
        patches = self.merge_norm(dense_features[:, 1:] * dense_features[:, :1])
        logits, regions = self.class_head(patches, text[None], None)
        boxes = torch.sigmoid(self.box_head(patches) + self.box_bias)
        return boxes, regions, logits


def load_owlvit(device, checkpoint=None):
    from transformers import CLIPTokenizer, OwlViTForObjectDetection

    location = checkpoint or DEFAULT_CHECKPOINT
    revision = DEFAULT_REVISION if location == DEFAULT_CHECKPOINT else None
    model = OwlViTForObjectDetection.from_pretrained(location, revision=revision)
    tokenizer = CLIPTokenizer.from_pretrained(location, revision=revision)
    return OwlViTDetector(model, tokenizer).to(device).eval()
