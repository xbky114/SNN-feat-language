"""Frozen ANN targets and dataset metadata shared by visual training stages."""

import importlib
from collections.abc import Mapping

import torch
from torch import nn
from torch.nn import functional as F


class FrozenCLIPTeacher(nn.Module):
    """Keep both pretrained ANN towers frozen, including evaluation behavior."""

    def __init__(self, model):
        super().__init__()
        self.model = model.requires_grad_(False)
        self.train(False)

    def train(self, mode=True):
        # Calling train() on an enclosing module must not enable teacher dropout.
        super().train(False)
        return self

    @torch.no_grad()
    def get_image_features(self, pixel_values):
        self.train(False)
        return self.model.get_image_features(pixel_values=pixel_values)

    @torch.no_grad()
    def class_text_features(self, classes, templates, tokenizer):
        """Return [embedding, class] weights with the original training scale.

        Normalize each prompt embedding, then average templates without a second
        normalization. Keep the original 20-token padding policy, with explicit
        truncation so long ImageNet synonyms cannot exceed that context length.
        """
        self.train(False)
        device = next(self.model.parameters()).device
        candidates = []
        for name in classes:
            tokens = tokenizer(
                text=[template.format(name) for template in templates],
                return_tensors="pt", max_length=20, padding="max_length",
                truncation=True,
            )
            tokens = {key: value.to(device) for key, value in tokens.items()}
            features = self.model.get_text_features(
                input_ids=tokens["input_ids"], attention_mask=tokens["attention_mask"],
            )
            candidates.append(F.normalize(features, p=2, dim=-1).mean(dim=0))
        return torch.stack(candidates, dim=1)


def dataset_text_contract(dataset_name, trainset, valset):
    """Use dataset target order, never an independently ordered class-name list.

    Torchvision ImageNet classes are synonym tuples in WNID/target order; choose
    the first human-readable synonym. Other adapters may provide plain strings.
    Templates remain dataset-specific and can be extended for future datasets.
    """
    train_classes = tuple(trainset.classes)
    val_classes = tuple(valset.classes)
    if train_classes != val_classes:
        raise ValueError("Training and validation class order must match")
    if hasattr(trainset, "wnids") or hasattr(valset, "wnids"):
        if tuple(getattr(trainset, "wnids", ())) != tuple(getattr(valset, "wnids", ())):
            raise ValueError("Training and validation WNID order must match")
    classes = tuple(names if isinstance(names, str) else names[0] for names in train_classes)
    if not classes:
        raise ValueError("Dataset must contain classes")
    if hasattr(trainset, "templates"):
        return classes, tuple(trainset.templates)
    dataset_name = "ImageNet_1k" if dataset_name == "imnet" else dataset_name
    module = importlib.import_module(f"language.label_sentence.{dataset_name}")
    return classes, tuple(module.templates)


def extract_pixel_values(images):
    """Accept processor default-collated batches or ordinary NCHW tensors."""
    pixels = images["pixel_values"] if isinstance(images, Mapping) else images
    if isinstance(pixels, (list, tuple)):
        if len(pixels) != 1:
            raise ValueError("Expected one pixel tensor per image processor output")
        pixels = pixels[0]
    if pixels.ndim == 5 and pixels.shape[1] == 1:
        pixels = pixels[:, 0]
    if pixels.ndim != 4:
        raise ValueError("Expected pixel values with shape [batch, channels, height, width]")
    return pixels
