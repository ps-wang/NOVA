"""Cached NTU25 bone and perturbation-acceleration penalties; PyTorch only."""
import math

import torch


NTU25_EDGES = (
    (0, 1), (1, 20), (2, 20), (3, 2), (4, 20), (5, 4), (6, 5), (7, 6),
    (8, 20), (9, 8), (10, 9), (11, 10), (12, 0), (13, 12), (14, 13),
    (15, 14), (16, 0), (17, 16), (18, 17), (19, 18), (21, 22), (22, 7),
    (23, 24), (24, 11),
)


class KMR:
    """Positive penalty for a descent objective, evaluated on original coordinates.

    Padding and time differences crossing padding are excluded using clean data.
    """

    def __init__(self, clean, epsilon, *, bone_weight=0., smooth_weight=0.):
        self.bone_weight = float(bone_weight)
        self.smooth_weight = float(smooth_weight)
        self.epsilon = float(epsilon)
        if not math.isfinite(self.epsilon) or self.epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        if any(not math.isfinite(w) or w < 0
               for w in (self.bone_weight, self.smooth_weight)):
            raise ValueError("perceptual weights must be finite and nonnegative")
        self.enabled = self.bone_weight > 0 or self.smooth_weight > 0
        if not self.enabled:
            return
        if clean.ndim != 5 or clean.size(1) != 3 or clean.size(3) != 25:
            raise ValueError("perceptual penalties expect [B,3,T,25,M]")
        self.clean = clean.detach().clone()
        valid = self.clean.ne(0).any(dim=(1, 3), keepdim=True)
        if self.bone_weight:
            self.edges = torch.tensor(NTU25_EDGES, device=clean.device)
            self.lengths = self.bone_lengths(self.clean)
            self.bone_mask = valid[:, 0].expand_as(self.lengths) & (self.lengths > 1e-8)
            floors = []
            for lengths, mask in zip(self.lengths, self.bone_mask):
                positive = lengths[mask]
                floors.append(.1 * positive.median() if positive.numel()
                              else lengths.new_tensor(1e-8))
            self.length_scale = torch.maximum(
                self.lengths, torch.stack(floors).clamp_min(1e-8)[:, None, None, None])
            self.bone_count = self.bone_mask.flatten(1).sum(1).clamp_min(1)
        if self.smooth_weight:
            self.time_mask = valid[:, 0, 2:] & valid[:, 0, 1:-1] & valid[:, 0, :-2]
            self.time_count = (self.time_mask.flatten(1).sum(1) * clean.size(3)).clamp_min(1)

    def bone_lengths(self, data):
        vectors = data.index_select(3, self.edges[:, 0]) - data.index_select(3, self.edges[:, 1])
        return vectors.norm(dim=1)

    def __call__(self, current):
        if not self.enabled:
            return current.new_zeros(())
        if current.shape != self.clean.shape:
            raise ValueError("current must match the bound clean batch")
        penalty = current.new_zeros(())
        if self.bone_weight:
            relative = (self.bone_lengths(current) - self.lengths) / self.length_scale
            bone = (relative.square() * self.bone_mask).flatten(1).sum(1) / self.bone_count
            penalty = penalty + self.bone_weight * bone.mean()
        if self.smooth_weight:
            delta = current - self.clean
            acceleration = delta[:, :, 2:] - 2 * delta[:, :, 1:-1] + delta[:, :, :-2]
            values = acceleration.square().sum(1) / self.epsilon ** 2
            smooth = (values * self.time_mask).flatten(1).sum(1) / self.time_count
            penalty = penalty + self.smooth_weight * smooth.mean()
        return penalty
