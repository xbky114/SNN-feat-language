"""FP32 execution for converted OWLv2 modules with resident FP16 parameters."""

import torch
from torch import nn
from torch.nn import functional as F

try:
    from . import _attention_triton as attention_kernels
except ImportError:
    attention_kernels = None


class FP32Affine(nn.Module):
    """Widen parameters for one operation, keeping only the originals registered."""

    def __init__(self, op):
        super().__init__()
        self.op = op

    @property
    def weight(self):
        return self.op.weight

    def forward(self, x):
        op = self.op
        weight = op.weight.float() if op.weight is not None else None
        bias = op.bias.float() if op.bias is not None else None
        if isinstance(op, nn.Linear):
            return F.linear(x.float(), weight, bias)
        if isinstance(op, nn.Conv2d):
            return op._conv_forward(x.float(), weight, bias)
        return F.layer_norm(x.float(), op.normalized_shape, weight, bias, op.eps)


def wrap_fp32_affines(module):
    for name, child in module.named_children():
        if isinstance(child, (nn.Linear, nn.Conv2d, nn.LayerNorm)):
            setattr(module, name, FP32Affine(child))
        else:
            wrap_fp32_affines(child)


class CompensatedSoftmaxSpikes(nn.Module):
    """Cache t * softmax(mean scores); consume its difference in the probability neuron."""

    def __init__(self, softmax, neuron):
        super().__init__()
        self.softmax = softmax
        self.neuron = neuron
        self.reset_state()

    def reset_state(self):
        self.total = None
        self.previous_scaled = None
        self.neuron.reset_state()

    def forward(self, scores):
        if (self.total is None or self.total.shape != scores.shape
                or self.total.device != scores.device or self.total.dtype != scores.dtype):
            self.reset_state()
            self.total = scores.clone()
            self.previous_scaled = torch.zeros_like(scores)
            mean = scores
        elif (attention_kernels is not None and scores.is_cuda and scores.dtype == torch.float32
              and scores.is_contiguous() and self.total.is_contiguous() and scores.numel()):
            mean = attention_kernels.accumulate_mean(self.total, scores, self.neuron.T + 1)
        else:
            self.total.add_(scores)
            mean = self.total / (self.neuron.T + 1)
        step = self.neuron.T + 1
        probability = self.softmax(mean)
        return self.neuron.forward_scaled(probability, self.previous_scaled, step)
