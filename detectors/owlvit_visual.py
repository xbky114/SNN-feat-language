"""Dense OWLv2 vision tower with explicit ECMT operations."""

import torch
from torch import nn
from torch.nn import functional as F

try:
    from torch.nn.attention import SDPBackend, sdpa_kernel
except ImportError:  # PyTorch 2.1 and 2.2
    sdpa_kernel = None

from to_snn.prototype import ConversionPlan, ConversionTarget


def _flash_attention(query, key, value, scale=None):
    if sdpa_kernel is None:
        backend = torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False,
                                                 enable_mem_efficient=False)
    else:
        backend = sdpa_kernel(SDPBackend.FLASH_ATTENTION)
    with backend:
        return F.scaled_dot_product_attention(query, key, value, scale=scale)


def supports_fp16_flash(device):
    device = torch.device(device)
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    if torch.cuda.get_device_capability(device)[0] < 8:
        return False
    # Probe the actual PyTorch build with the 64-wide heads used by both OWLv2 towers.
    query = torch.zeros(1, 1, 8, 64, dtype=torch.float16, device=device)
    try:
        _flash_attention(query, query, query)
    except RuntimeError as error:
        message = str(error).lower()
        if "no available kernel" in message or "not compiled with flash" in message:
            return False
        raise
    return True


def resolve_ann_precision(precision, device):
    if precision == "fp32":
        return "fp32"
    if supports_fp16_flash(device):
        return "fp16"
    if precision == "fp16":
        raise ValueError("--precision fp16 requires CUDA with FP16 Flash Attention support")
    return "fp32"


class Matmul(nn.Module):
    def forward(self, left, right):
        return torch.matmul(left, right)


class VisionAttention(nn.Module):
    # Older serialized ECMT modules also use the explicit operations below.
    use_flash_attention = False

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
        query = self._split_heads(self.query(self.q_proj(x)))
        key = self._split_heads(self.key(self.k_proj(x)))
        value = self._split_heads(self.value(self.v_proj(x)))
        if self.use_flash_attention:
            attended = _flash_attention(query, key, value, scale=self.scale)
        else:
            scores = self.qk(query * self.scale, key.transpose(-1, -2))
            weights = self.probabilities(self.softmax(scores))
            attended = self.av(weights, value)
        attended = attended.transpose(1, 2).reshape_as(x)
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

    def prepare_fp16_ecmt(self, fused):
        """Prepare the converted copy of a half-precision ANN for explicit FP32 recurrence."""
        from to_snn.ECMT.precision import CompensatedSoftmaxSpikes, wrap_fp32_affines

        wrap_fp32_affines(self)
        for block in self.blocks:
            attention = block.attention
            attention.use_flash_attention = False
            if fused:
                attention.qk.fuse_updates = attention.av.fuse_updates = True
                attention.probabilities = CompensatedSoftmaxSpikes(
                    attention.softmax.function, attention.probabilities[1])
                attention.softmax = nn.Identity()

    def embed_pixels(self, pixels):
        return self.embeddings(pixels.to(self.embeddings.patch_embedding.weight.dtype))

    def forward(self, pixels):
        return self.post_norm(self.blocks(self.pre_norm(self.embed_pixels(pixels))))

    @torch.no_grad()
    def ecmt_steps(self, pixels, timesteps):
        """Run all timesteps of a block before releasing its attention histories."""
        with torch.autocast(pixels.device.type, enabled=False):
            steps = [self.embed_pixels(pixels)] * timesteps
            for layer in (self.pre_norm, *self.blocks, self.post_norm):
                try:
                    for i, tokens in enumerate(steps):
                        steps[i] = layer(tokens)
                finally:
                    for module in layer.modules():
                        if hasattr(module, "reset_state"):
                            module.reset_state()
        return steps

    def conversion_plan(self, backend):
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
            "backend": backend,
            "required_kinds": tuple(dict.fromkeys(kind for _, kind in per_block)),
            "expected_paths": tuple(target.path for target in targets),
        })
