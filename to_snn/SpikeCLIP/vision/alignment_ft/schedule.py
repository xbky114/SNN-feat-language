"""Epoch schedules from the supplied SpikeCLIP training configuration."""
import math

from torch.optim.lr_scheduler import LRScheduler, LambdaLR


class _ClampedCosineLR(LRScheduler):
    def __init__(self, optimizer, T_max, eta_min):
        self.T_max = T_max
        self.eta_min = eta_min
        super().__init__(optimizer)

    def get_lr(self):
        progress = min(self.last_epoch, self.T_max) / self.T_max
        return [self.eta_min + (base_lr - self.eta_min) *
                (1 + math.cos(math.pi * progress)) / 2
                for base_lr in self.base_lrs]


def build_scheduler(optimizer, stage, T_max=50, eta_min=5e-4):
    """Start at epoch zero; call step after each completed training epoch."""
    if stage == 'finetune':
        return LambdaLR(optimizer, lambda epoch: 1.)
    return _ClampedCosineLR(optimizer, T_max, eta_min)
