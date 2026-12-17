"""Layer placement and parameter groups for wav2vec 2.0 CTC."""

import torch
from torch import nn
from transformers import Wav2Vec2ForCTC

from ..config import EXPERT_LR, FROZEN_INDICES, SAMPLE_RATE, SHARED_INDICES, SHARED_LR
from .experts import ExpertLayer


class AcousticModel:
    def __init__(self, model_dir, device, fast):
        self.net = Wav2Vec2ForCTC.from_pretrained(
            model_dir, ctc_loss_reduction="mean", local_files_only=True
        ).to(device).eval()
        self.net.requires_grad_(False)
        self.experts = []
        self.ordinary = []
        index = 0
        frames_per_second = float(SAMPLE_RATE)
        for name, module in list(self.net.named_modules()):
            if not isinstance(module, (nn.Conv1d, nn.LayerNorm, nn.GroupNorm, nn.Linear)):
                continue
            if index in SHARED_INDICES:
                self.ordinary.extend(module.parameters(recurse=False))
            elif index not in FROZEN_INDICES and not isinstance(module, nn.Linear):
                count = 4 if 11 <= index <= 48 else 9
                expert = ExpertLayer(module, count, int(frames_per_second), fast)
                parent, _, attr = name.rpartition(".")
                setattr(self.net.get_submodule(parent), attr, expert)
                self.experts.append(expert)
            if isinstance(module, nn.Conv1d):
                frames_per_second /= module.stride[0]
            index += 1

        shared, convolution, normalization = [], [], []
        for layer in self.experts:
            shared.append(layer.weight)
            if layer.has_bias:
                shared.append(layer.bias)
            if layer.convolution:
                convolution.append(layer.experts_weight)
                if layer.has_bias:
                    convolution.append(layer.experts_bias)
            else:
                normalization.extend([layer.experts_bias, layer.experts_weight])
            normalization.extend(layer.router.parameters())
        shared.extend(self.ordinary)
        self.trainable = shared + convolution + normalization
        for parameter in self.trainable:
            parameter.requires_grad_(True)
        self.optimizer = torch.optim.AdamW(
            [
                {"params": shared, "lr": SHARED_LR},
                {"params": convolution, "lr": EXPERT_LR},
                {"params": normalization, "lr": EXPERT_LR},
            ],
            lr=SHARED_LR,
            weight_decay=0.0,
        )
        self.frontend_weights = [
            p for m in self.net.wav2vec2.feature_extractor.modules()
            if isinstance(m, nn.Conv1d) for p in m.parameters(recurse=False)
        ]

    def reset_routes(self):
        for layer in self.experts:
            layer.index = None
            layer.first_topk = None

    def set_fast_routes(self):
        indices = torch.stack([layer.first_topk.reshape(()) for layer in self.experts]).tolist()
        for layer, index in zip(self.experts, indices):
            layer.index = index

    def mask_fast_gradients(self):
        slices = []
        for layer in self.experts:
            for parameter in layer.router.parameters():
                parameter.grad = None
            for parameter in (layer.experts_weight, layer.experts_bias):
                if parameter.grad is None:
                    continue
                tensors = [parameter.grad]
                state = self.optimizer.state.get(parameter, {})
                if state:
                    tensors.extend([state["exp_avg"], state["exp_avg_sq"]])
                for tensor in tensors:
                    if layer.index:
                        slices.append(tensor[:layer.index])
                    if layer.index + 1 < layer.num_experts:
                        slices.append(tensor[layer.index + 1:])
        if slices:
            torch._foreach_zero_(slices)
