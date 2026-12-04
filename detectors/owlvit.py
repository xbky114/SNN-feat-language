"""OWLv2 detector with dense patch features for ANN and ECMT evaluation."""

import hashlib
import json

import numpy as np
import torch

from .base import DetectorAdapter
from .owlvit_visual import DenseVision


class ScenicPreprocess:
    """Pad bottom/right with gray, resize the square, then apply CLIP normalization."""

    def __init__(self, size):
        from transformers import Owlv2ImageProcessor

        self.size = size
        self.processor = Owlv2ImageProcessor(size={"height": size, "width": size})

    def __call__(self, image):
        rgb = np.asarray(image.convert("RGB")).transpose(2, 0, 1)
        pixels = self.processor(images=rgb, input_data_format="channels_first")["pixel_values"][0]
        return torch.from_numpy(pixels)


class OwlViTDetector(DetectorAdapter):
    def __init__(self, model, tokenizer, name):
        super().__init__()
        self.name = name
        self.config = config = model.config
        self.visual = DenseVision(model.owlv2.vision_model)
        self.preprocess = ScenicPreprocess(config.vision_config.image_size)
        self.text_model = model.owlv2.text_model
        self.text_projection = model.owlv2.text_projection
        self.tokenizer = tokenizer
        self.context_length = config.text_config.max_position_embeddings
        self.merge_norm = model.layer_norm
        self.class_head = model.class_head
        self.box_head = model.box_head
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
        return self.visual.conversion_plan(self.name)

    def enable_fp16_flash_attention(self):
        self.half()
        for block in self.visual.blocks:
            block.attention.use_flash_attention = True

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


def load_owlvit(name, location, revision, device):
    from transformers import CLIPTokenizer, Owlv2ForObjectDetection

    model = Owlv2ForObjectDetection.from_pretrained(location, revision=revision)
    tokenizer = CLIPTokenizer.from_pretrained(location, revision=revision)
    return OwlViTDetector(model, tokenizer, name).to(device).eval()
