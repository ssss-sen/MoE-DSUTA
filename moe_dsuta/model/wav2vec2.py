"""Layer placement and parameter groups for wav2vec 2.0 Base."""

import torch
from transformers import Wav2Vec2ForCTC

from ..config import EXPERT_LR, ROUTED_ENCODER_NORMS, SAMPLE_RATE, SHARED_LR
from .active_adamw import ActiveAdamW
from .experts import ExpertLayer


class AcousticModel:
    def __init__(self, model_dir, device, fast):
        self.net = Wav2Vec2ForCTC.from_pretrained(
            model_dir, ctc_loss_reduction="mean", local_files_only=True
        ).to(device).eval()
        self.net.requires_grad_(False)
        self.experts = []
        shared = []
        rate = SAMPLE_RATE

        def route(parent, name):
            base = getattr(parent, name)
            shared.extend(base.parameters(recurse=False))
            layer = ExpertLayer(base, int(rate), fast)
            setattr(parent, name, layer)
            self.experts.append(layer)

        backbone = self.net.wav2vec2
        for i, block in enumerate(backbone.feature_extractor.conv_layers):
            stride = block.conv.stride[0]
            if i == 0:
                route(block, "layer_norm")
            else:
                route(block, "conv")
            rate /= stride

        route(backbone.feature_projection, "layer_norm")
        route(backbone.encoder, "layer_norm")
        norms = [(block, name) for block in backbone.encoder.layers
                 for name in ("layer_norm", "final_layer_norm")]
        for block, name in norms[:ROUTED_ENCODER_NORMS]:
            route(block, name)
        for block, name in norms[ROUTED_ENCODER_NORMS:]:
            shared.extend(getattr(block, name).parameters())

        if fast:
            for parameter in shared:
                parameter.requires_grad_(True)
            residuals = [p for layer in self.experts for p in layer.residual_parameters()]
            self.optimizer = torch.optim.AdamW(
                [{"params": shared, "lr": SHARED_LR}, {"params": residuals, "lr": EXPERT_LR}],
                weight_decay=0.0,
            )
        else:
            self.optimizer = ActiveAdamW(self.experts)

    def reset_routes(self):
        for layer in self.experts:
            layer.index = None

    def mask_fast_gradients(self):
        for layer in self.experts:
            for parameter in layer.router.parameters():
                parameter.grad = None
            # The route stays fixed and the fast AdamW state starts empty.
            inactive = torch.ones_like(layer.router.bias, dtype=torch.bool)
            inactive.index_fill_(0, layer.index, False)
            for residual in layer.residual_parameters():
                residual.grad.flatten(1).masked_fill_(inactive[:, None], 0)
