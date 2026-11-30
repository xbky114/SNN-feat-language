"""Dense OWL-ViT vision tower with explicit ECMT operations."""

import torch
from torch import nn

from to_snn.prototype import ConversionPlan, ConversionTarget


class Matmul(nn.Module):
    def forward(self, left, right):
        return torch.matmul(left, right)


class VisionAttention(nn.Module):
    def __init__(self, attention):
        super().__init__()
        self.heads = attention.num_heads
        self.scale = attention.scale
        self.q_proj = attention.q_proj
        self.k_proj = attention.k_proj
        self.v_proj = attention.v_proj
        self.out_proj = attention.out_proj
        self.qkv_input = nn.Identity()
        self.query = nn.Identity()
        self.key = nn.Identity()
        self.value = nn.Identity()
        self.qk = Matmul()
        self.softmax = nn.Softmax(dim=-1)
        self.probabilities = nn.Identity()
        self.av = Matmul()
        self.out_input = nn.Identity()

    def _split_heads(self, x):
        batch, tokens, width = x.shape
        return x.reshape(batch, tokens, self.heads, width // self.heads).transpose(1, 2)

    def forward(self, x):
        x = self.qkv_input(x)
        query = self._split_heads(self.query(self.q_proj(x))) * self.scale
        key = self._split_heads(self.key(self.k_proj(x)))
        value = self._split_heads(self.value(self.v_proj(x)))
        scores = self.qk(query, key.transpose(-1, -2))
        weights = self.probabilities(self.softmax(scores))
        attended = self.av(weights, value).transpose(1, 2).reshape_as(x)
        return self.out_proj(self.out_input(attended))


class VisionBlock(nn.Module):
    def __init__(self, layer):
        super().__init__()
        self.norm1 = layer.layer_norm1
        self.attention = VisionAttention(layer.self_attn)
        self.norm2 = layer.layer_norm2
        self.fc1_input = nn.Identity()
        self.fc1 = layer.mlp.fc1
        self.activation = layer.mlp.activation_fn
        self.fc2_input = nn.Identity()
        self.fc2 = layer.mlp.fc2

    def forward(self, tokens):
        tokens = tokens + self.attention(self.norm1(tokens))
        hidden = self.fc1(self.fc1_input(self.norm2(tokens)))
        return tokens + self.fc2(self.fc2_input(self.activation(hidden)))


class DenseVision(nn.Module):
    """Return all post-normalized tokens, including CLS for the ANN merge."""

    def __init__(self, vision):
        super().__init__()
        self.embeddings = vision.embeddings
        self.pre_norm = vision.pre_layernorm
        self.blocks = nn.Sequential(*(VisionBlock(layer) for layer in vision.encoder.layers))
        self.post_norm = vision.post_layernorm

    def forward(self, pixels):
        tokens = self.embeddings(pixels.to(self.embeddings.patch_embedding.weight.dtype))
        return self.post_norm(self.blocks(self.pre_norm(tokens)))

    def conversion_plan(self):
        per_block = (
            ("norm1", "layernorm"), ("attention.qkv_input", "qkv"),
            ("attention.query", "q"), ("attention.key", "k"), ("attention.value", "v"),
            ("attention.qk", "qk"), ("attention.softmax", "softmax"),
            ("attention.probabilities", "softmax_neuron"), ("attention.av", "av"),
            ("attention.out_input", "linear"), ("norm2", "layernorm"),
            ("fc1_input", "linear"), ("activation", "quickgelu"), ("fc2_input", "linear"),
        )
        targets = [ConversionTarget("pre_norm", "layernorm")]
        for index in range(len(self.blocks)):
            targets.extend(ConversionTarget(f"blocks.{index}.{path}", kind) for path, kind in per_block)
        targets.append(ConversionTarget("post_norm", "layernorm"))
        return ConversionPlan(tuple(targets), {
            "backend": "owlvit-base-patch16",
            "required_kinds": tuple(dict.fromkeys(kind for _, kind in per_block)),
            "expected_paths": tuple(target.path for target in targets),
        })
