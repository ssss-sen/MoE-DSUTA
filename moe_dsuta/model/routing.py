"""Per-layer routing statistics shared by the fast and slow models."""

import torch

from ..config import NUM_EXPERTS, ROUTER_MIX, ROUTER_STD_FLOOR, ROUTER_WARMUP


class RoutingHistory:
    def __init__(self, device):
        self.count = torch.zeros((), dtype=torch.long, device=device)
        self.mean = torch.zeros(NUM_EXPERTS, device=device)
        self.m2 = torch.zeros_like(self.mean)
        self.window = []

    def probabilities(self, logits, fast):
        if not fast:
            self.window.append(logits.detach())

        raw = logits.softmax(dim=-1)
        centered = logits - logits.mean(dim=-1, keepdim=True)
        std = (self.m2 / self.count.clamp_min(1)).clamp_min(ROUTER_STD_FLOOR ** 2).sqrt()
        calibrated = ((centered - self.mean) / std).softmax(dim=-1)
        mixed = raw.lerp(calibrated, ROUTER_MIX)
        return torch.where(self.count >= ROUTER_WARMUP, mixed, raw)

    @torch.no_grad()
    def commit(self):
        # Merge the completed window only after all its routes have been chosen.
        scores = torch.cat(self.window)
        self.window.clear()
        scores = scores - scores.mean(dim=-1, keepdim=True)
        n = len(scores)
        total = self.count + n
        mean = scores.mean(dim=0)
        delta = mean - self.mean
        self.m2.add_((scores - mean).square().sum(0) + delta.square() * self.count * n / total)
        self.mean.add_(delta * n / total)
        self.count.add_(n)
