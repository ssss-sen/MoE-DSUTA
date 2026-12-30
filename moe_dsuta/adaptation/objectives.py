"""Unsupervised test-time loss for the fast and slow models."""

import torch

from ..config import BLANK_WEIGHT, ENTROPY_WEIGHT, L2_WEIGHT, NONBLANK_THRESHOLD, TEMPERATURE


def softmax_entropy(logits):
    return -(logits.softmax(dim=-1) * logits.log_softmax(dim=-1)).sum(dim=-1)


def minimum_class_confusion(logits):
    probabilities = logits.softmax(dim=-1)
    weights = 1 + torch.exp(-softmax_entropy(logits).detach())
    weights = logits.shape[1] * weights / weights.sum()
    confusion = torch.matmul(probabilities.mul(weights.unsqueeze(-1)).transpose(2, 1), probabilities)
    confusion = confusion / confusion.sum(dim=-1, keepdim=True)
    return (confusion.sum() - confusion[0].trace()) / logits.shape[-1]


def adaptation_loss(logits, model, initial):
    # Keep the entropy and MCC branches separate in the backward graph.
    nonblank = logits.argmax(dim=-1) != 0
    nonblank_entropy = softmax_entropy(logits / TEMPERATURE)[nonblank]
    ent = nonblank_entropy.mean(0).mean() if len(nonblank_entropy) else logits.new_zeros(())
    mcc = minimum_class_confusion(logits / TEMPERATURE)
    loss = ENTROPY_WEIGHT * ent + (1 - ENTROPY_WEIGHT) * mcc

    reg = 0.0
    for name, parameter in model.net.named_parameters():
        if parameter.requires_grad:
            reg += torch.sum((parameter - initial[name]) ** 2)
    loss = loss + L2_WEIGHT * reg
    if nonblank.float().mean() < NONBLANK_THRESHOLD:
        loss = loss + BLANK_WEIGHT * logits.softmax(dim=-1)[..., 0].mean()
    return loss

