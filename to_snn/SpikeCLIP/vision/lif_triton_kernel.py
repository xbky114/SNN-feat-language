"""Triton 2-compatible temporal fusion; loaded lazily by lif_triton."""
import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable


@triton.jit
def _forward(X, Initial, Spikes, Voltage, Overdrive, N: tl.constexpr,
             T: tl.constexpr, TAU: tl.constexpr, THRESHOLD: tl.constexpr,
             BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    v = tl.load(Initial + i, mask, other=0).to(tl.float32)
    for t in range(T):
        x = tl.load(X + t * N + i, mask, other=0).to(tl.float32)
        # Round at the same eager-Torch tensor-operation boundaries, including
        # FP16 subtraction before division. Do not fuse charge into an FMA.
        delta = (x - v).to(X.dtype.element_ty).to(tl.float32)
        delta = (delta / TAU).to(X.dtype.element_ty).to(tl.float32)
        h = (v + delta).to(X.dtype.element_ty).to(tl.float32)
        overdrive = (h - THRESHOLD).to(X.dtype.element_ty).to(tl.float32)
        spike = (overdrive >= 0).to(tl.float32)
        v = ((1. - spike) * h).to(X.dtype.element_ty).to(tl.float32)
        tl.store(Spikes + t * N + i, spike, mask)
        tl.store(Voltage + t * N + i, v, mask)
        tl.store(Overdrive + t * N + i, overdrive, mask)


@triton.jit
def _backward(GradSpike, GradVoltage, Spikes, Overdrive, GradX, GradInitial,
              N: tl.constexpr, T: tl.constexpr, TAU: tl.constexpr,
              ALPHA: tl.constexpr, HAS_GS: tl.constexpr, HAS_GV: tl.constexpr,
              BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = i < N
    carry = tl.full((BLOCK,), 0, tl.float32)
    for step in range(T):
        t = T - 1 - step
        p = t * N + i
        spike = tl.load(Spikes + p, mask, other=0).to(tl.float32)
        overdrive = tl.load(Overdrive + p, mask, other=0).to(tl.float32)
        scaled = (overdrive * ALPHA).to(Spikes.dtype.element_ty).to(tl.float32)
        sigmoid = (1. / (1. + tl.exp(-scaled))).to(Spikes.dtype.element_ty).to(tl.float32)
        gs = tl.full((BLOCK,), 0, tl.float32)
        gv = tl.full((BLOCK,), 0, tl.float32)
        if HAS_GS:
            gs = tl.load(GradSpike + p, mask, other=0).to(tl.float32)
        if HAS_GV:
            gv = tl.load(GradVoltage + p, mask, other=0).to(tl.float32)
        # Match Sigmoid.backward's multiplication order and dtype rounding.
        sg = (1. - sigmoid).to(Spikes.dtype.element_ty).to(tl.float32)
        sg = (gs * sg).to(Spikes.dtype.element_ty).to(tl.float32)
        sg = (sg * sigmoid).to(Spikes.dtype.element_ty).to(tl.float32)
        sg = (sg * ALPHA).to(Spikes.dtype.element_ty).to(tl.float32)
        gv = (gv + carry).to(Spikes.dtype.element_ty).to(tl.float32)
        gh = (gv * (1. - spike)).to(Spikes.dtype.element_ty).to(tl.float32)
        gh = (gh + sg).to(Spikes.dtype.element_ty).to(tl.float32)
        gx = (gh / TAU).to(Spikes.dtype.element_ty).to(tl.float32)
        carry = (gh - gx).to(Spikes.dtype.element_ty).to(tl.float32)
        tl.store(GradX + p, gx, mask)
    tl.store(GradInitial + i, carry, mask)


class _MultiStepLIF(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, initial, tau, threshold, alpha):
        x, initial = x.contiguous(), initial.contiguous()
        spikes = torch.empty_like(x)
        voltage = torch.empty_like(x)
        overdrive = torch.empty_like(x)
        n = x[0].numel()
        with torch.cuda.device(x.device):
            _forward[(triton.cdiv(n, 256),)](x, initial, spikes, voltage, overdrive,
                n, x.shape[0], tau, threshold, 256)
        ctx.save_for_backward(spikes, overdrive)
        ctx.tau, ctx.alpha = tau, alpha
        ctx.set_materialize_grads(False)
        return spikes, voltage

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_spike, grad_voltage):
        spikes, overdrive = ctx.saved_tensors
        gx = torch.empty_like(spikes)
        gi = torch.empty_like(spikes[0])
        n = gi.numel()
        if grad_spike is not None:
            grad_spike = grad_spike.contiguous()
        if grad_voltage is not None:
            grad_voltage = grad_voltage.contiguous()
        with torch.cuda.device(spikes.device):
            _backward[(triton.cdiv(n, 256),)](
                grad_spike if grad_spike is not None else spikes,
                grad_voltage if grad_voltage is not None else spikes,
                spikes, overdrive, gx, gi, n, spikes.shape[0], ctx.tau, ctx.alpha,
                grad_spike is not None, grad_voltage is not None, 256,
                )
        return gx, gi, None, None, None


multi_step_lif = _MultiStepLIF.apply
