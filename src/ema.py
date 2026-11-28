"""Averaged detector weights for evaluation, independent of the training model."""

from copy import deepcopy
import math

import torch


class DetectionEMA:
    def __init__(self, model, decay=0.9999, warmup_updates=2000):
        if not math.isfinite(decay) or not 0 <= decay < 1:
            raise ValueError("ema_decay must be finite and in [0, 1).")
        if not isinstance(warmup_updates, int) or isinstance(warmup_updates, bool) or warmup_updates < 0:
            raise ValueError("ema_warmup_updates must be a nonnegative integer.")
        self.decay = decay
        self.warmup_updates = warmup_updates
        self.updates = 0
        self.averaged_model = deepcopy(model).eval().requires_grad_(False)

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        fraction = -math.expm1(-self.updates / self.warmup_updates) if self.warmup_updates else 1.0
        decay = self.decay * fraction
        current = dict(model.named_parameters())
        current.update(model.named_buffers())
        # HF detector heads can be referenced from multiple module paths. Named
        # tensors deduplicate aliases so a shared weight is averaged only once.
        averaged_tensors = list(self.averaged_model.named_parameters()) + list(self.averaged_model.named_buffers())
        for name, averaged in averaged_tensors:
            value = current[name].detach()
            if averaged.is_floating_point():
                averaged.lerp_(value, 1.0 - decay)
            else:
                # Counters and integer buffers cannot be averaged.
                averaged.copy_(value)

    def state_dict(self):
        return {"weights": self.averaged_model.state_dict(), "updates": self.updates,
                "decay": self.decay, "warmup_updates": self.warmup_updates}

    def load_state_dict(self, state):
        if state["decay"] != self.decay or state["warmup_updates"] != self.warmup_updates:
            raise ValueError("EMA settings differ from the saved checkpoint.")
        if not isinstance(state["updates"], int) or state["updates"] < 0:
            raise ValueError("Invalid EMA update count in checkpoint.")
        self.averaged_model.load_state_dict(state["weights"], strict=True)
        self.updates = state["updates"]


def build_rtdetr_ema(model, settings, resume_state=None):
    enabled = settings.get("use_ema", False)
    if not isinstance(enabled, bool):
        raise ValueError("use_ema must be true or false.")
    saved = resume_state.get("ema") if resume_state is not None else None
    if not enabled:
        if saved is not None:
            raise ValueError("Checkpoint contains EMA; resume with its saved use_ema setting.")
        return None
    if resume_state is not None and saved is None:
        raise ValueError("No EMA state in checkpoint. Start a new fine-tuning run to enable EMA.")
    ema = DetectionEMA(model, decay=float(settings.get("ema_decay", 0.9999)),
                       warmup_updates=settings.get("ema_warmup_updates", 2000))
    if saved is not None:
        ema.load_state_dict(saved)
    return ema
