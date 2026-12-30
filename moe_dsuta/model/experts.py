"""Utterance-routed residual experts for Wav2Vec2-CTC."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from ..config import NUM_EXPERTS
from .routing import RoutingHistory


@torch.jit.script
def apply_layernorm(x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor,
                    eps: float) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, unbiased=False, keepdim=True)
    normalized = (x - mean) / torch.sqrt(var + eps)
    return normalized * weight.unsqueeze(1) + bias.unsqueeze(1)


@torch.jit.script
def apply_groupnorm(x: torch.Tensor, groups: int, weight: torch.Tensor, bias: torch.Tensor,
                    eps: float) -> torch.Tensor:
    batch, channels, frames = x.shape
    grouped = x.view(batch, groups, -1)
    mean = grouped.mean(dim=-1, keepdim=True)
    var = grouped.var(dim=-1, unbiased=False, keepdim=True)
    normalized = ((grouped - mean) / torch.sqrt(var + eps)).view(batch, channels, frames)
    return normalized * weight.unsqueeze(-1) + bias.unsqueeze(-1)


class ExpertLayer(nn.Module):
    def __init__(self, base, frames_per_second, fast):
        super().__init__()
        self.base = base
        self.weight = base.weight
        self.frames_per_second = frames_per_second
        self.convolution = isinstance(base, nn.Conv1d)
        self.fast = fast
        self.index = None
        self.has_bias = base.bias is not None
        device = self.weight.device

        # Preserve the seeded router initialization when zeroing residuals.
        init_weight = torch.randn((NUM_EXPERTS, *self.weight.shape), device=device)
        self.experts_weight = nn.Parameter(init_weight.mul_(0.0))
        if self.has_bias:
            self.bias = base.bias
            init_bias = torch.randn((NUM_EXPERTS, *self.bias.shape), device=device)
            self.experts_bias = nn.Parameter(init_bias.mul_(0.0))

        if not fast:
            self.history = RoutingHistory(device)
            self.register_buffer("window_hits", torch.zeros(NUM_EXPERTS, device=device, dtype=torch.bool),
                                 persistent=False)
        width = base.in_channels if self.convolution else self.weight.numel()
        self.router = nn.Linear(width, NUM_EXPERTS, device=device)
        nn.init.xavier_normal_(self.router.weight)
        nn.init.zeros_(self.router.bias)

    def probabilities(self, x):
        if self.convolution:
            batch, channels, length = x.shape
            frames = self.frames_per_second
            chunks = math.ceil(length / frames)
            padded = F.pad(x, (0, chunks * frames - length))
            pooled = padded.view(batch, channels, chunks, frames).mean(dim=-1)
            pooled = pooled.transpose(1, 2).mean(dim=1)
        elif isinstance(self.base, nn.LayerNorm):
            pooled = x.mean(dim=1)
        else:
            pooled = x.mean(dim=2)
        return self.history.probabilities(self.router(pooled), self.fast)

    def residual_parameters(self):
        yield self.experts_weight
        if self.has_bias:
            yield self.experts_bias

    def fast_parameters(self, x):
        if self.index is None:
            with torch.no_grad():
                self.index = self.probabilities(x).topk(1, dim=-1).indices.flatten()
        weight = self.weight + self.experts_weight.index_select(0, self.index)
        bias = self.bias + self.experts_bias.index_select(0, self.index) if self.has_bias else None
        return weight, bias

    def slow_parameters(self, x):
        probs = self.probabilities(x)
        winner = probs.topk(1, dim=-1).indices
        hard = torch.zeros_like(probs).scatter_(1, winner, 1.0)
        self.window_hits.logical_or_(hard[0].bool())
        # Top-1 in the forward pass, soft probabilities for the router gradient.
        gate = hard + (probs - probs.detach())
        residual = (self.experts_weight.flatten(1) * gate.T).sum(dim=0)
        weight = self.weight + residual.view_as(self.weight)
        bias = None
        if self.has_bias:
            bias = self.bias + (self.experts_bias * gate.T).sum(dim=0)
            bias = bias.unsqueeze(0)
        return weight.unsqueeze(0), bias

    def forward(self, x):
        base = self.base
        weight, bias = self.fast_parameters(x) if self.fast else self.slow_parameters(x)
        if self.convolution:
            return F.conv1d(
                x, weight[0], bias[0] if self.has_bias else None,
                base.stride, base.padding, base.dilation, base.groups,
            )
        if isinstance(base, nn.LayerNorm):
            if self.fast:
                return F.layer_norm(x, (x.shape[-1],), weight[0], bias[0], base.eps)
            return apply_layernorm(x, weight, bias, base.eps)
        return apply_groupnorm(x, base.num_groups, weight, bias, base.eps)

