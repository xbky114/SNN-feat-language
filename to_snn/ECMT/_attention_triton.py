"""FP32 kernels for ECMT attention state updates."""

import torch
import triton
import triton.language as tl

try:
    from triton.language.math import mul_rn
except ImportError:
    from triton.language.extra.cuda.libdevice import mul_rn


@triton.jit
def _accumulate_mean(total, scores, mean, inverse_steps, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < size
    value = tl.load(total + i, valid, other=0.) + tl.load(scores + i, valid, other=0.)
    tl.store(total + i, value, valid)
    tl.store(mean + i, mul_rn(value, inverse_steps * 1.), valid)


def accumulate_mean(total, scores, steps):
    mean = torch.empty_like(scores)
    size = scores.numel()
    with torch.cuda.device(scores.device):
        _accumulate_mean[(triton.cdiv(size, 512),)](total, scores, mean, 1. / steps, size, 512)
    return mean


@triton.jit
def _update(history, current, left_cross, right_cross, size, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < size
    old = tl.load(history + i, valid, other=0.)
    xy = tl.load(current + i, valid, other=0.)
    a = tl.load(left_cross + i, valid, other=0.)
    b = tl.load(right_cross + i, valid, other=0.)
    tl.store(history + i, old + ((xy + a) + b), valid)


@triton.jit
def _readout(output, history, current, left_cross, right_cross, size,
             inverse_steps, inverse_product_steps, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = i < size
    total = tl.load(history + i, valid, other=0.)
    xy = tl.load(current + i, valid, other=0.)
    a = tl.load(left_cross + i, valid, other=0.)
    b = tl.load(right_cross + i, valid, other=0.)
    # PyTorch's scalar divisions multiply by rounded reciprocals on CUDA.
    # Keep both roundings before subtraction, including when a divisor equals one.
    terms = mul_rn((a + b) - xy, inverse_steps * 1.)
    correction = mul_rn(total, inverse_product_steps * 1.)
    tl.store(output + i, terms - correction, valid)


def update(history, current, left_cross, right_cross):
    size = current.numel()
    with torch.cuda.device(current.device):
        _update[(triton.cdiv(size, 512),)](history, current, left_cross, right_cross, size, 512)


def readout(history, current, left_cross, right_cross, previous_steps):
    size = current.numel()
    output = torch.empty_like(current)
    with torch.cuda.device(current.device):
        _readout[(triton.cdiv(size, 512),)](
            output, history, current, left_cross, right_cross, size,
            1. / previous_steps, 1. / (previous_steps * (previous_steps + 1)), 512)
    return output
