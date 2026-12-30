"""Fast per-utterance adaptation and persistent slow updates.

The fast--slow schedule and entropy/MCC objective follow ASR-TTA
(https://github.com/hhhaaahhhaa/ASR-TTA).
"""

import torch
from transformers import Wav2Vec2Processor

from ..config import FAST_STEPS, SAMPLE_RATE, SLOW_WINDOW
from ..model import AcousticModel
from .objectives import adaptation_loss


class MoEDSUTA:
    def __init__(self, model_dir, device="cuda"):
        self.device = torch.device(device)
        self.processor = Wav2Vec2Processor.from_pretrained(
            model_dir, sampling_rate=SAMPLE_RATE, local_files_only=True
        )
        self.fast = AcousticModel(model_dir, self.device, fast=True)
        self.slow = AcousticModel(model_dir, self.device, fast=False)
        fast_params = {name: p for name, p in self.fast.net.named_parameters() if p.requires_grad}
        self.initial = {name: p.detach().clone() for name, p in fast_params.items()}
        self.slow.net.load_state_dict(self.initial, strict=False)
        # Include fast-only weights so their updates are discarded after each utterance.
        slow_params = dict(self.slow.net.named_parameters())
        self._reset_pairs = [(p, slow_params[name]) for name, p in fast_params.items()]
        for fast, slow in zip(self.fast.experts, self.slow.experts):
            fast.history = slow.history
        self.buffer = []
        self.fast_updates = 0
        self.slow_updates = 0

    def inputs(self, waveform):
        return self.processor(
            audio=[waveform], sampling_rate=SAMPLE_RATE,
            return_tensors="pt", padding="longest",
        ).to(self.device)

    @torch.no_grad()
    def start_fast(self):
        self.fast.optimizer.state.clear()
        for fast, slow in self._reset_pairs:
            fast.copy_(slow)
        self.fast.reset_routes()

    def update_slow(self):
        model = self.slow
        model.optimizer.zero_grad(set_to_none=True)
        for waveform in self.buffer:
            logits = model.net(**self.inputs(waveform)).logits
            loss = adaptation_loss(logits, model, self.initial)
            (loss / SLOW_WINDOW).backward()
        model.optimizer.step()
        model.optimizer.zero_grad(set_to_none=True)
        for layer in model.experts:
            layer.history.commit()
        self.buffer.clear()
        self.slow_updates += 1

    def transcribe(self, waveform):
        self.start_fast()
        model = self.fast
        for _ in range(FAST_STEPS):
            model.optimizer.zero_grad(set_to_none=True)
            logits = model.net(**self.inputs(waveform)).logits
            adaptation_loss(logits, model, self.initial).backward()
            model.mask_fast_gradients()
            model.optimizer.step()
            self.fast_updates += 1
        model.optimizer.zero_grad(set_to_none=True)
        with torch.no_grad():
            logits = model.net(**self.inputs(waveform)).logits
            text = self.processor.batch_decode(logits.argmax(dim=-1))[0]

        self.buffer.append(waveform)
        if len(self.buffer) == SLOW_WINDOW:
            self.update_slow()
        return text
