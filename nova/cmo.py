"""Multi-view competitive margin objective and per-batch NOVA state."""
import math
from .cra import CRA

import torch
import torch.nn.functional as F


def person_frame_mask(clean):
    """Fixed clean-derived mask, broadcastable to [B,C,T,V,M]."""
    return clean.ne(0).any(dim=(1, 3), keepdim=True).detach()


def _negative_ce(logits, labels):
    return -F.cross_entropy(logits, labels)


class NOVA(CRA):
    """Build a descent loss/gradient; the host updates x -= step * normalize(g).

    Only class IDs and weights persist between iterations, through explicit
    NegativeTargets. Model outputs and gradients are always recomputed.
    """

    def __init__(self, weight=3.0, top_k=10, refresh_interval=10,
                 time_shifts=(-1, 0, 1), mirror=True, weight_temperature=1.0,
                 view_chunk_size=1, freeze_targets_epoch=-1):
        self.weight = float(weight)
        self.top_k = int(top_k)
        self.refresh_interval = int(refresh_interval)
        self.time_shifts = tuple(dict.fromkeys(int(shift) for shift in time_shifts))
        self.mirror = bool(mirror)
        self.weight_temperature = float(weight_temperature)
        self.view_chunk_size = int(view_chunk_size)
        self.freeze_targets_epoch = int(freeze_targets_epoch)
        if not math.isfinite(self.weight) or self.weight < 0:
            raise ValueError("weight must be finite and nonnegative")
        if self.top_k < 1 or self.refresh_interval < 0:
            raise ValueError("top_k must be positive; refresh_interval must be nonnegative")
        if not math.isfinite(self.weight_temperature) or self.weight_temperature <= 0:
            raise ValueError("weight_temperature must be finite and positive")
        if 0 not in self.time_shifts:
            raise ValueError("time_shifts must include the original view (0)")
        if self.view_chunk_size < 1:
            raise ValueError("view_chunk_size must be positive")

    @staticmethod
    def translate_time(data, shift):
        """Translate with replicated boundaries; no cyclic wraparound."""
        if shift == 0:
            return data
        frames = data.size(2)
        if abs(shift) >= frames:
            raise ValueError("temporal translation must be shorter than the sequence")
        if shift > 0:
            edge = data[:, :, :1].expand(-1, -1, shift, -1, -1)
            return torch.cat((edge, data[:, :, :frames - shift]), dim=2)
        amount = -shift
        edge = data[:, :, -1:].expand(-1, -1, amount, -1, -1)
        return torch.cat((data[:, :, amount:], edge), dim=2)

    @staticmethod
    def mirror_ntu25(data):
        """Swap NTU left/right joints and reflect x around each person's root."""
        if data.size(1) != 3 or data.size(3) != 25:
            raise ValueError("mirror expects NTU coordinates shaped [B,3,T,25,M]")
        permutation = torch.tensor(
            [0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7,
             16, 17, 18, 19, 12, 13, 14, 15, 20, 23, 24, 21, 22],
            device=data.device,
        )
        mirrored = data.index_select(3, permutation)
        root_x = mirrored[:, :1, :, :1, :]
        return torch.cat((2.0 * root_x - mirrored[:, :1], mirrored[:, 1:]), dim=1)


    def should_refresh(self, iteration):
        """Iterations are zero-based. An interval of 0 selects only initially."""
        return iteration == 0 or (
            self.refresh_interval > 0 and iteration % self.refresh_interval == 0
            and (self.freeze_targets_epoch < 0 or iteration < self.freeze_targets_epoch)
        )

    def bind(self, clean, epsilon, *, bone_weight=0., smooth_weight=0.):
        """Create fresh per-batch state and cache clean geometry once."""
        return NOVABatch(self, clean, epsilon, bone_weight, smooth_weight)

    def view_logits(self, forward, current, logits=None):
        """Batch views only for an eval-mode, sample-independent forward."""
        inputs = [] if logits is not None else [current]
        inputs.extend(self.translate_time(current, shift)
                      for shift in self.time_shifts if shift)
        if self.mirror:
            inputs.append(self.mirror_ntu25(current))
        outputs = [] if logits is None else [logits]
        batch_size = len(current)
        for start in range(0, len(inputs), self.view_chunk_size):
            chunk = inputs[start:start + self.view_chunk_size]
            packed = chunk[0] if len(chunk) == 1 else torch.cat(chunk, dim=0)
            values = forward(packed)
            if values.ndim != 2 or len(values) != len(chunk) * batch_size:
                raise ValueError("forward must preserve the packed batch dimension")
            outputs.extend(values.split(batch_size))
        return outputs


    def loss(self, forward, current, labels, iteration, targets=None, *,
             logits=None, base_loss=None, perceptual=None):
        """Return (descent_loss, detached_margin, targets).

        forward maps a current view to [B, classes] logits. Optional logits
        must be the original view from this exact current input/graph.
        base_loss(logits, labels) must return a scalar loss to MINIMIZE;
        by default it is -CE for an untargeted attack.
        """
        if current.ndim != 5 or not len(current) or iteration < 0:
            raise ValueError("current must be nonempty [B,C,T,V,M]; iteration must be nonnegative")
        views = self.view_logits(forward, current, logits)
        if any(view.ndim != 2 or view.size(0) != len(labels) or view.size(1) < 2
               for view in views):
            raise ValueError("forward must return [batch, classes] logits with at least two classes")
        base_loss = _negative_ce if base_loss is None else base_loss
        if self.weight == 0:
            loss = torch.stack([base_loss(view, labels) for view in views]).mean()
            if perceptual is not None:
                loss = loss + perceptual(current)
            return loss, loss.detach().new_zeros(()), None
        if targets is None or self.should_refresh(iteration):
            targets = self.select_targets(views, labels)
        indices, weights = targets.indices.detach(), targets.weights.detach()
        losses, pulls = [], []
        for view in views:
            true_logits = view.gather(1, labels[:, None]).squeeze(1)
            weighted_logits = (view.gather(1, indices) * weights).sum(dim=1)
            pull = (true_logits - weighted_logits).mean()
            losses.append(base_loss(view, labels) + self.weight * pull)
            pulls.append(pull)
        loss = torch.stack(losses).mean()
        if perceptual is not None:
            loss = loss + perceptual(current)
        return loss, torch.stack(pulls).mean().detach(), targets

    def gradient(self, forward, current, labels, iteration, targets=None, *,
                 valid_mask, logits=None, base_loss=None, perceptual=None):
        """Return (raw_descent_gradient, detached_margin, targets), one backward.

        current must require gradients. valid_mask must be fixed from clean.
        For a host using ascent, negate the returned gradient before updating.
        """
        if not current.requires_grad:
            raise ValueError("current must require gradients")
        loss, pull, targets = self.loss(
            forward, current, labels, iteration, targets, logits=logits,
            base_loss=base_loss, perceptual=perceptual)
        gradient = torch.autograd.grad(loss, current)[0]
        return gradient * valid_mask.to(dtype=gradient.dtype), pull, targets


class NOVABatch:
    """One clean batch, fixed mask/geometry, and detached dynamic targets."""

    def __init__(self, objective, clean, epsilon, bone_weight, smooth_weight):
        from .kmr import KMR

        self.objective = objective
        self.valid_mask = person_frame_mask(clean)
        self.perceptual = KMR(
            clean, epsilon, bone_weight=bone_weight, smooth_weight=smooth_weight)
        self.targets = None

    def loss(self, forward, current, labels, iteration, *, logits=None, base_loss=None):
        loss, pull, self.targets = self.objective.loss(
            forward, current, labels, iteration, self.targets,
            logits=logits, base_loss=base_loss, perceptual=self.perceptual)
        return loss, pull

    def gradient(self, forward, current, labels, iteration, *, logits=None, base_loss=None):
        loss, pull = self.loss(forward, current, labels, iteration,
                               logits=logits, base_loss=base_loss)
        gradient = torch.autograd.grad(loss, current)[0]
        return gradient * self.valid_mask.to(gradient.dtype), pull
