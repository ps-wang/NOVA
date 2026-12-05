from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class NegativeTargets:
    """Detached class IDs and weights. Reset to None at each new batch."""
    indices: torch.Tensor
    weights: torch.Tensor



class CRA:
    """Competitive Response Aggregation."""

    @staticmethod
    def standardize_negative_logits(logits, labels):
        negative_mask = torch.ones_like(logits, dtype=torch.bool)
        negative_mask.scatter_(1, labels[:, None], False)
        negatives = logits[negative_mask].view(logits.size(0), -1)
        center = negatives.mean(dim=1, keepdim=True)
        scale = negatives.std(dim=1, unbiased=False, keepdim=True).clamp_min(1e-6)
        return (logits - center) / scale

    @torch.no_grad()
    def select_targets(self, view_logits, labels):
        """Select Top-K from mean standardized scores, excluding ground truth."""
        scores = torch.stack([
            self.standardize_negative_logits(logits.detach(), labels)
            for logits in view_logits
        ]).mean(dim=0)
        scores.scatter_(1, labels[:, None], -float("inf"))
        values, indices = scores.topk(min(self.top_k, scores.size(1) - 1), dim=1)
        weights = F.softmax(values / self.weight_temperature, dim=1)
        return NegativeTargets(indices.detach(), weights.detach())
