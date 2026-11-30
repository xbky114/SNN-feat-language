"""Fused multi-step LIF for the repository's detached hard-reset neurons.

The Torch path remains the reference and CPU fallback. Triton is imported only
on a supported CUDA forward, so CPU-only installations need no Triton package.
The class retains SpikingJelly's memory/reset and checkpoint interfaces.
"""
import importlib.util

import torch
from spikingjelly.clock_driven import surrogate
from spikingjelly.clock_driven.neuron import MultiStepLIFNode as TorchMultiStepLIFNode


class MultiStepLIFNode(TorchMultiStepLIFNode):
    def __init__(self, *args, backend='torch', **kwargs):
        if backend not in ('torch', 'auto', 'triton'):
            raise ValueError('neuron backend must be torch, auto, or triton')
        super().__init__(*args, backend='torch', **kwargs)
        self.acceleration_backend = backend

    def forward(self, x_seq):
        if self.acceleration_backend == 'torch':
            return super().forward(x_seq)
        supported = (x_seq.is_cuda and x_seq.dtype in (torch.float16, torch.float32)
                     and x_seq.ndim > 1 and x_seq.numel() > 0
                     and self.detach_reset and self.decay_input and self.v_reset == 0.
                     and type(self.surrogate_function) is surrogate.Sigmoid
                     and self.surrogate_function.spiking
                     and importlib.util.find_spec('triton') is not None
                     and ((isinstance(self.v, float) and self.v == 0.)
                          or (torch.is_tensor(self.v) and self.v.shape == x_seq.shape[1:]
                              and self.v.device == x_seq.device and self.v.dtype == x_seq.dtype)))
        if not supported:
            if self.acceleration_backend == 'triton':
                raise ValueError('Triton LIF requires CUDA FP16/FP32, decay_input=True, '
                                 'v_reset=0, detach_reset=True, spiking Sigmoid surrogate, '
                                 'and a matching state tensor (or initial zero)')
            return super().forward(x_seq)
        from vision.lif_triton_kernel import multi_step_lif
        if isinstance(self.v, float):
            initial = torch.full_like(x_seq[0], self.v)
        else:
            initial = self.v
        spikes, self.v_seq = multi_step_lif(x_seq, initial, self.tau,
            self.v_threshold, self.surrogate_function.alpha)
        self.v = self.v_seq[-1]
        return spikes


def set_neuron_backend(model, backend):
    """Select execution without changing neuron parameters or state_dict keys."""
    if backend not in ('torch', 'auto', 'triton'):
        raise ValueError('neuron backend must be torch, auto, or triton')
    for module in model.modules():
        if isinstance(module, MultiStepLIFNode):
            module.acceleration_backend = backend
    return model
