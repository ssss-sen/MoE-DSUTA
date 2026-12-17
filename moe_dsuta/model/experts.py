"""Utterance-routed residual experts for Wav2Vec2-CTC."""

import math
from typing import Tuple

import torch
from torch import nn
from torch.nn import functional as F



@torch.jit.script
def fuse_normalization(experts_weight: torch.Tensor, experts_bias: torch.Tensor,
                       indices: torch.Tensor, coeff: torch.Tensor, weight: torch.Tensor,
                       bias: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    batch, count = indices.shape
    width = experts_weight.size(1)
    selected = indices.unsqueeze(-1).expand(batch, count, width)
    weights = experts_weight.unsqueeze(0).expand(batch, -1, -1).gather(1, selected)
    c = coeff.gather(1, indices).unsqueeze(-1)
    fused_weight = (weights * c).sum(1) + weight.unsqueeze(0)
    biases = experts_bias.unsqueeze(0).expand(batch, -1, -1).gather(1, selected)
    fused_bias = (biases * c).sum(1) + bias.unsqueeze(0)
    return fused_weight, fused_bias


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
    def __init__(self, base, num_experts, frames_per_second, fast):
        super().__init__()
        self.base = base
        self.weight = base.weight
        self.num_experts = num_experts
        self.frames_per_second = frames_per_second
        self.convolution = isinstance(base, nn.Conv1d)
        self.fast = fast
        self.index = None
        self.first_topk = None
        self.has_bias = base.bias is not None
        device = self.weight.device

        # all3 residuals start at zero. Keep the original random draws so
        # seeded router initialization stays aligned with the experiment.
        init_weight = torch.randn((num_experts, *self.weight.shape), device=device)
        self.experts_weight = nn.Parameter(init_weight.mul_(0.0))
        if self.has_bias:
            self.bias = base.bias
            init_bias = torch.randn((num_experts, *self.bias.shape), device=device)
            self.experts_bias = nn.Parameter(init_bias.mul_(0.0))
        else:
            self.register_buffer("bias", torch.empty(0, device=device))
            self.register_buffer("experts_bias", torch.empty(0, device=device))

        width = base.in_channels if self.convolution else self.weight.numel()
        self.router = nn.Linear(width, num_experts, device=device)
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
        return self.router(pooled).softmax(dim=-1)

    def fused_parameters(self, indices, coefficients):
        if not self.convolution:
            return fuse_normalization(self.experts_weight, self.experts_bias, indices,
                                      coefficients, self.weight, self.bias)
        batch = indices.shape[0]
        coefficients = coefficients.gather(1, indices).unsqueeze(-1)
        weight = self.experts_weight.flatten(1)
        weights = weight.unsqueeze(0).expand(batch, -1, -1)
        selected = weights.gather(1, indices.unsqueeze(-1).expand(-1, -1, weight.shape[1]))
        weight = (selected * coefficients).sum(dim=1)
        weight = (weight + self.weight.view(-1).unsqueeze(0)).view(batch, *self.weight.shape)
        if self.has_bias:
            biases = self.experts_bias.unsqueeze(0).expand(batch, -1, -1)
            selected = biases.gather(1, indices.unsqueeze(-1).expand(-1, -1, self.bias.numel()))
            bias = (selected * coefficients).sum(dim=1) + self.bias.unsqueeze(0)
        else:
            bias = self.bias
        return weight, bias

    def forward(self, x):
        base = self.base
        if self.fast and self.index is not None:
            weight = (self.weight + self.experts_weight[self.index]).unsqueeze(0)
            bias = (self.bias + self.experts_bias[self.index]).unsqueeze(0) if self.has_bias else self.bias
        else:
            if self.fast:
                with torch.no_grad():
                    probs = self.probabilities(x)
                    self.first_topk = probs.topk(1, dim=-1).indices
                    coefficients = torch.zeros_like(probs).scatter_(1, self.first_topk, 1.0)
                indices = self.first_topk
            else:
                probs = self.probabilities(x)
                indices = torch.arange(self.num_experts, device=x.device).expand(x.shape[0], -1)
                values = probs.gather(1, indices)
                values = values / values.detach().sum(dim=-1, keepdim=True)
                coefficients = torch.zeros_like(probs).scatter_(1, indices, values)
            weight, bias = self.fused_parameters(indices, coefficients)

        # Both branches process one utterance per forward pass.
        if self.convolution:
            _, channels, frames = x.shape
            _, out_channels, group_channels, kernel = weight.shape
            out = F.conv1d(
                x.view(1, channels, frames), weight.view(out_channels, group_channels, kernel),
                bias.view(out_channels) if self.has_bias else None,
                base.stride, base.padding, base.dilation, base.groups,
            )
            return out.view(1, out_channels, out.shape[-1])
        if isinstance(base, nn.LayerNorm):
            if self.fast:
                return F.layer_norm(x, (x.shape[-1],), weight[0], bias[0], base.eps)
            return apply_layernorm(x, weight, bias, base.eps)
        return apply_groupnorm(x, base.num_groups, weight, bias, base.eps)

