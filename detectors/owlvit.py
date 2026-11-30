"""OWL-ViT v1 in PyTorch, with the Scenic detection evaluation transform."""

import hashlib
import json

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
        self.config = config = model.config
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

    def checkpoint_fingerprint(self):
        config = self.config.to_dict()
        for section in (config, config["vision_config"], config["text_config"]):
            section.pop("_name_or_path", None)
            section.pop("transformers_version", None)
        tokenizer = self.tokenizer
        settings = {
            "config": config,
            "context_length": self.context_length,
            "vocabulary": tokenizer.get_vocab(),
            "merges": sorted(tokenizer.bpe_ranks, key=tokenizer.bpe_ranks.get),
            "special_tokens": tokenizer.special_tokens_map,
            "added_tokens": {i: t.__getstate__() for i, t in tokenizer.added_tokens_decoder.items()},
            "padding_side": tokenizer.padding_side,
            "truncation_side": tokenizer.truncation_side,
        }
        digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
        # Stream each tensor through host memory so hashing a CUDA detector
        # requires at most one parameter's worth of extra host storage.
        for name, tensor in sorted(self.state_dict().items()):
            header = [name, list(tensor.shape), str(tensor.dtype)]
            digest.update(json.dumps(header).encode())
            data = tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8)
            digest.update(data.numpy())
        return digest.hexdigest()

    def conversion_plan(self):
        return self.visual.conversion_plan()

    def encode_text(self, texts):
        tokens = self.tokenizer(texts, padding="max_length", truncation=True,
                                max_length=self.context_length, return_tensors="pt")
        tokens = tokens.to(self.text_projection.weight.device)
        pooled = self.text_model(**tokens).pooler_output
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
