"""Offline A100 compute benchmark; no dataset, pretrained weights, or downloads.

Run from the repo: CUDA_VISIBLE_DEVICES=1 python scripts/benchmark_neurons.py
Numbers exclude I/O, validation, first-time compilation and checkpoint writes.
"""
import argparse
import copy
import json
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
import torch.nn.functional as F
from transformers import CLIPConfig, CLIPModel
from spikingjelly.clock_driven import functional
from model import vision_encoder
from vision.lif_triton import set_neuron_backend
from vision.alignment_ft.contracts import FrozenCLIPTeacher
from vision.alignment_ft.runner import train_batch


def student(backend):
    return vision_encoder(in_channels=3, target_dim=512, embed_dims=384,
        num_heads=8, mlp_ratios=4, depths=4, T=8, neuron_backend=backend).cuda()


def compare():
    """Default-size model: output and both retained-graph parameter gradients."""
    for strict in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = not strict
        torch.backends.cudnn.deterministic = strict
        torch.manual_seed(29)
        reference = student('torch')
        fused = copy.deepcopy(reference)
        set_neuron_backend(fused, 'triton')
        x = torch.randn(8, 3, 32, 32, device='cuda')
        target = torch.randn(8, 512, device='cuda')
        for amp in (False, True):
            with torch.autocast('cuda', enabled=amp):
                a, b = reference(x), fused(x)
                losses_a = [(F.normalize(a, dim=-1)*target).sum()/8, a.square().mean()]
                losses_b = [(F.normalize(b, dim=-1)*target).sum()/8, b.square().mean()]
            for index, (la, lb) in enumerate(zip(losses_a, losses_b)):
                ga = torch.autograd.grad(la*64, tuple(reference.parameters()), retain_graph=index == 0)
                gb = torch.autograd.grad(lb*64, tuple(fused.parameters()), retain_graph=index == 0)
                ga = torch.cat([g.flatten().float() for g in ga])
                gb = torch.cat([g.flatten().float() for g in gb])
                print(json.dumps(dict(strict_fp32=strict, amp=amp, loss=index,
                    output_maxdiff=(a-b).abs().max().item(),
                    gradient_maxdiff=(ga-gb).abs().max().item(),
                    gradient_relative_l2=((ga-gb).norm()/ga.norm()).item())), flush=True)
            functional.reset_net(reference)
            functional.reset_net(fused)
        del reference, fused


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--batchsize', type=int, default=64)
    p.add_argument('--warmup', type=int, default=6)
    p.add_argument('--steps', type=int, default=16)
    p.add_argument('--repeats', type=int, default=3)
    p.add_argument('--check_numerics', action='store_true')
    args = p.parse_args()
    if min(args.batchsize, args.warmup, args.steps, args.repeats) <= 0:
        p.error('batchsize, warmup, steps, repeats must be positive')
    torch.set_num_threads(1)
    torch.manual_seed(42)
    if args.check_numerics:
        compare()
        return
    config = CLIPConfig(vision_config=dict(hidden_size=768, intermediate_size=3072,
        num_hidden_layers=12, num_attention_heads=12, image_size=224, patch_size=16),
        projection_dim=512)
    teacher = FrozenCLIPTeacher(CLIPModel(config)).cuda()
    images = torch.randn(args.batchsize, 3, 224, 224, device='cuda')
    target = torch.zeros(args.batchsize, dtype=torch.long, device='cuda')
    reference_features = torch.randn(args.batchsize, 512, device='cuda')

    class CachedTeacher:
        def get_image_features(self, _images):
            return reference_features

    for backend in ('torch', 'triton'):
        for name, source in [('full_teacher', teacher), ('cached_teacher', CachedTeacher())]:
            torch.manual_seed(42)
            model = student(backend)
            optimizer = torch.optim.Adam(model.parameters(), lr=.005, amsgrad=True)
            scaler = torch.cuda.amp.GradScaler()
            def step():
                train_batch(model, source, None, images, target, optimizer,
                            'alignment', device='cuda', scaler=scaler)
            for _ in range(args.warmup):
                step()
            samples = []
            for _ in range(args.repeats):
                torch.cuda.synchronize()
                start = time.perf_counter()
                for _ in range(args.steps):
                    step()
                torch.cuda.synchronize()
                samples.append((time.perf_counter()-start)/args.steps)
            print(json.dumps(dict(backend=backend, mode=name, batchsize=args.batchsize,
                                  step_seconds=samples)), flush=True)
            del model, optimizer, scaler


if __name__ == '__main__':
    main()
