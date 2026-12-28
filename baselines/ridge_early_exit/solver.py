"""Streaming multi-output Ridge regression with an unpenalized intercept."""

import math

import torch


def validate_penalty(value):
    if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
        raise ValueError("--ridge-lambda must be positive and finite")


class RidgeSolver:
    def __init__(self, dimensions: dict[int, int], output_dim: int, ridge_lambda: float,
                 device="cpu"):
        validate_penalty(ridge_lambda)
        self.ridge_lambda = ridge_lambda
        self.count = 0
        # Centering subtracts large raw moments. Accumulate and solve in float64.
        self.sum_y = torch.zeros(output_dim, dtype=torch.float64, device=device)
        self.sum_x = {i: self.sum_y.new_zeros(d) for i, d in dimensions.items()}
        self.xtx = {i: self.sum_y.new_zeros(d, d) for i, d in dimensions.items()}
        self.xty = {i: self.sum_y.new_zeros(d, output_dim) for i, d in dimensions.items()}

    @torch.no_grad()
    def update(self, features: dict[int, torch.Tensor], target: torch.Tensor):
        if target.ndim != 2 or target.shape[1] != self.sum_y.numel():
            raise ValueError("Invalid target dimensions")
        if features.keys() != self.sum_x.keys():
            raise ValueError("Missing or unexpected block features")
        for i, feature in features.items():
            if feature.shape != (len(target), self.sum_x[i].numel()):
                raise ValueError(f"Invalid feature dimensions for block {i}")
        y = target.to(self.sum_y)
        self.count += len(y)
        self.sum_y += y.sum(dim=0)
        for i, feature in features.items():
            x = feature.to(self.sum_y)
            self.sum_x[i] += x.sum(dim=0)
            self.xtx[i].addmm_(x.T, x)
            self.xty[i].addmm_(x.T, y)

    def solve(self) -> dict[int, tuple[torch.Tensor, torch.Tensor]]:
        """Return W and b for each exit, with images represented as rows."""
        if not self.count:
            raise ValueError("Ridge requires at least one fitting example")
        mean_y = self.sum_y / self.count
        heads = {}
        for i, sum_x in self.sum_x.items():
            mean_x = sum_x / self.count
            gram = self.xtx[i] - torch.outer(sum_x, mean_x)
            gram.diagonal().add_(self.ridge_lambda)
            rhs = self.xty[i] - torch.outer(sum_x, mean_y)
            if not torch.isfinite(gram).all() or not torch.isfinite(rhs).all():
                raise ValueError(f"Non-finite Ridge statistics for block {i}")
            weight = torch.linalg.solve(gram, rhs)
            heads[i] = (weight, mean_y - mean_x @ weight)
        return heads
