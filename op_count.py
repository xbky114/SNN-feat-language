"""Count visual-tower operations using the conventions in docs/FLOPS_AND_SOP.md."""
import argparse
from contextlib import ExitStack, contextmanager
from math import prod

import torch
from torch import nn
from torch.nn import functional as F
from torch.overrides import TorchFunctionMode
from torch.utils.flop_counter import FlopCounterMode

from CLIPs import get_clip


def _conv_macs(inputs, weight, *args, out_shape, **kwargs):
    return prod(out_shape) * prod(weight[1:])


def _matrix_macs(left, right, *args, out_shape, **kwargs):
    return prod(out_shape) * left[-1]


def _addmm_macs(bias, left, right, *args, out_shape, **kwargs):
    return _matrix_macs(left, right, out_shape=out_shape)


@torch.inference_mode(False)
@torch.no_grad()
def count_ann_flops(visual: nn.Module, example_image: torch.Tensor) -> int:
    """Count dense scalar MACs for one image passed to an eval-mode visual tower."""
    if visual.training or example_image.ndim != 4 or example_image.shape[0] != 1:
        raise ValueError("expected an eval-mode visual tower and one NCHW image")
    aten = torch.ops.aten
    handlers = {
        aten.convolution: _conv_macs, aten._convolution: _conv_macs,
        aten.mm: _matrix_macs, aten.bmm: _matrix_macs,
        aten.addmm: _addmm_macs, aten.baddbmm: _addmm_macs,
    }
    with FlopCounterMode(display=False, custom_mapping=handlers) as counter:
        visual(example_image)
    counts = counter.get_flop_counts().get("Global", {})
    if counts.keys() - handlers.keys():
        raise ValueError(f"missing MAC rule for {counts.keys() - handlers.keys()}")
    return sum(counts.values())


def _spatial_coverage(size, outputs, kernel, stride, padding, dilation):
    """Number of receptive fields that contain each real input coordinate."""
    counts = [0] * size
    for output in range(outputs):
        start = output * stride - padding
        for offset in range(kernel):
            index = start + offset * dilation
            if 0 <= index < size:
                counts[index] += 1
    return torch.tensor(counts, dtype=torch.int64)


def _conv_sops(cache, x, weight, output, stride, padding, dilation, groups):
    spatial = x.shape[2:]
    kernel = weight.shape[2:]
    if isinstance(stride, int):
        stride = (stride,) * len(spatial)
    if isinstance(padding, int):
        padding = (padding,) * len(spatial)
    if isinstance(dilation, int):
        dilation = (dilation,) * len(spatial)
    fanout = weight.shape[0] // groups
    if all(k == 1 for k in kernel) and all(s == 1 for s in stride) and not any(padding):
        return x.count_nonzero() * fanout
    key = (spatial, output.shape[2:], kernel, stride, padding, dilation, x.device)
    if key not in cache:
        axes = [_spatial_coverage(*axis) for axis in
                zip(spatial, output.shape[2:], kernel, stride, padding, dilation)]
        coverage = axes[0] if len(axes) == 1 else torch.outer(*axes)
        cache[key] = coverage.to(x.device)
    active = (x != 0).sum(dim=(0, 1), dtype=torch.int64)
    return (active * cache[key]).sum() * fanout


class _StepCounter(TorchFunctionMode):
    def __init__(self, coverage_cache, parameter_ids):
        self.coverage_cache = coverage_cache
        self.parameter_ids = parameter_ids
        self.input_weight = None
        self.flops = 0
        self.sops = 0
        self.compensation_pairs = None

    def begin_compensation(self, module, args):
        self.compensation_pairs = {}

    def end_compensation(self, module, args, output):
        self.compensation_pairs = None

    def count_conv(self, output, input, weight, bias=None, stride=1, padding=0,
                   dilation=1, groups=1):
        if self.input_weight is None:
            self.input_weight = weight
        if weight is self.input_weight:
            self.flops += output.numel() * prod(weight.shape[1:])
        else:
            self.sops += _conv_sops(self.coverage_cache, input, weight, output,
                                    stride, padding, dilation, groups)

    def count_linear(self, input, weight, bias=None):
        self.sops += input.count_nonzero() * weight.shape[0]

    def count_dynamic_product(self, left, right):
        if self.compensation_pairs is not None:
            key = (id(left), id(right))
            if key in self.compensation_pairs:
                return
            # Keep both operands alive until this invocation returns.
            self.compensation_pairs[key] = (left, right)
        left_counts = (left != 0).sum(dim=-2, dtype=torch.int64)
        right_counts = (right != 0).sum(dim=-1, dtype=torch.int64)
        self.sops += (left_counts * right_counts).sum()

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        output = func(*args, **kwargs)
        if func in (F.conv1d, F.conv2d):
            self.count_conv(output, *args, **kwargs)
        elif func is F.linear:
            self.count_linear(*args, **kwargs)
        elif func in (torch.matmul, torch.Tensor.matmul, torch.bmm, torch.Tensor.bmm,
                      torch.mm, torch.Tensor.mm):
            left = args[0] if args else kwargs["input"]
            right_name = "other" if func in (torch.matmul, torch.Tensor.matmul) else "mat2"
            right = args[1] if len(args) > 1 else kwargs[right_name]
            if id(right) in self.parameter_ids:
                self.sops += left.count_nonzero() * right.shape[-1]
            else:
                self.count_dynamic_product(left, right)
        return output


class SNNOpsCounter:
    """Accumulate batch totals at each one-based visual timestep."""
    def __init__(self, visual: nn.Module):
        from to_snn.ECMT.state import MatrixProductCompensation

        self._parameter_ids = {id(weight) for weight in visual.parameters()}
        self._compensations = [m for m in visual.modules()
                               if isinstance(m, MatrixProductCompensation)]
        self._coverage_cache = {}
        self._steps = {}

    @contextmanager
    def step(self, timestep: int):
        if timestep not in self._steps:
            self._steps[timestep] = _StepCounter(self._coverage_cache, self._parameter_ids)
        counts = self._steps[timestep]
        with ExitStack() as scope:
            for module in self._compensations:
                scope.enter_context(module.register_forward_pre_hook(counts.begin_compensation))
                scope.enter_context(module.register_forward_hook(counts.end_compensation))
            scope.callback(setattr, counts, "compensation_pairs", None)
            with counts:
                yield

    def per_timestep(self, samples: int) -> list[dict[str, float]]:
        return [
            {"flops_per_image": counts.flops / samples,
             "sop_per_image": int(counts.sops) / samples}
            for _, counts in sorted(self._steps.items())
        ]


def main():
    parser = argparse.ArgumentParser(description="Count dense visual MACs for one image")
    parser.add_argument("--clip", required=True)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    adapter = get_clip(args.clip, device=args.device)
    image = torch.zeros(1, 3, adapter.input_resolution, adapter.input_resolution,
                        dtype=adapter.dtype, device=args.device)
    print(count_ann_flops(adapter.visual.eval(), image))


if __name__ == "__main__":
    main()
