# -*- coding: utf-8 -*-
"""LoRA-MoE 线性层（LoRAMoE 思路）：基座冻结；专家 = B_e@A_e 低秩对（A 小随机、B 零初始化=零出生）；
每样本 top-k 路由；可选 Shazeer importance 均衡损失（MOE_LORA_BAL>0 时累积 lb_loss）。"""
import torch
from torch import nn
import torch.nn.functional as F


class MoELoRALinear(nn.Module):
    def __init__(self, idx, base_mod, num_expert=8, rank=8, topk=2, bal=0.0, device="cuda"):
        super().__init__()
        assert isinstance(base_mod, nn.Linear), "base_mod 必须是 nn.Linear"
        self.idx = idx
        self.base_mod = base_mod
        self.E, self.r, self.K = int(num_expert), int(rank), int(topk)
        self.bal = float(bal)
        in_f = base_mod.weight.shape[1]
        out_f = base_mod.weight.shape[0]
        for p in base_mod.parameters():
            p.requires_grad_(False)                      # 基座全冻结
        self.A = nn.Parameter(torch.randn(self.E, self.r, in_f, device=device) * 0.01)
        self.B = nn.Parameter(torch.zeros(self.E, out_f, self.r, device=device))
        self.router = nn.Linear(in_f, self.E, device=device)
        nn.init.xavier_normal_(self.router.weight)
        nn.init.zeros_(self.router.bias)
        self.lb_loss = torch.zeros((), device=device)
        self._logged = False

    def get_trainable_params(self):
        return [self.A, self.B, self.router.weight, self.router.bias]

    def get_topks(self, x3d):
        B, T, C = x3d.shape
        stat = x3d.mean(1)
        prob = F.softmax(self.router(stat), -1)
        vals, topks = torch.topk(prob, self.K, -1)
        coeff = torch.zeros_like(prob)
        coeff.scatter_(1, topks, vals / vals.detach().sum(-1, keepdim=True))
        if not self._logged:
            print("[LORA_MOE] idx=%d E=%d r=%d K=%d bal=%s (base frozen)"
                  % (self.idx, self.E, self.r, self.K, self.bal), flush=True)
            self._logged = True
        return coeff, topks, prob

    def forward(self, x3d):
        B, T, C = x3d.shape
        coeff, topks, prob = self.get_topks(x3d)
        out = self.base_mod(x3d)
        xf = x3d.reshape(B * T, C)
        for e in topks.unique().tolist():
            c = coeff[:, e]
            h = torch.mm(xf, self.A[e].t())
            d = torch.mm(h, self.B[e].t())
            out = out + c[:, None, None] * d.reshape(B, T, -1)
        if self.bal > 0:
            with torch.no_grad():
                f = torch.zeros(self.E, device=x3d.device)
                idx = topks.reshape(-1)
                f.scatter_add_(0, idx, torch.ones(idx.numel(), device=x3d.device))
                f = f / max(1, idx.numel())
            p = prob.mean(0)
            self.lb_loss = self.E * (p * f).sum()
        return out
