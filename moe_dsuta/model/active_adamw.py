"""AdamW with independent update counts for the slow experts."""

import torch
from torch import nn

from ..config import EXPERT_LR


class ActiveAdamW(torch.optim.AdamW):
    def __init__(self, layers):
        self.layers = layers
        self.rows = {}
        params = []
        for layer in layers:
            for tensor in layer.residual_parameters():
                # Each row shares storage with the stacked tensor used by autograd.
                rows = [nn.Parameter(row) for row in tensor.detach().unbind()]
                self.rows[tensor] = rows
                params.extend(rows)
            params.extend(layer.router.parameters())
        super().__init__(params, lr=EXPERT_LR, weight_decay=0.0)

    def step(self):
        hits = torch.stack([layer.window_hits for layer in self.layers]).tolist()
        for layer, active in zip(self.layers, hits):
            for tensor in layer.residual_parameters():
                for i, row in enumerate(self.rows[tensor]):
                    # A missing gradient keeps the weights, moments and step unchanged.
                    row.grad = tensor.grad[i] if active[i] else None
                tensor.grad = None
            layer.window_hits.zero_()
        super().step()
