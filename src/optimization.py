"""RT-DETR optimizer groups and schedules, stepped once per optimizer update."""

import math


def build_rtdetr_optimizer(model, settings):
    import torch

    learning_rate = float(settings["learning_rate"])
    backbone_rate = settings.get("backbone_learning_rate")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    # Preserve the one-group layout used by existing saved runs.
    parameters = model.parameters()
    if backbone_rate is not None:
        backbone_rate = float(backbone_rate)
        if not math.isfinite(backbone_rate) or backbone_rate <= 0:
            raise ValueError("backbone_learning_rate must be finite and positive.")
        backbone, detector = [], []
        for name, parameter in model.named_parameters():
            if parameter.requires_grad:
                (backbone if "backbone" in name.split(".") else detector).append(parameter)
        if not backbone or not detector:
            raise ValueError("Expected both backbone and detector trainable parameters.")
        # Detector first: the historical learning_rate CSV column remains detector LR.
        parameters = [
            {"params": detector, "lr": learning_rate, "name": "detector"},
            {"params": backbone, "lr": backbone_rate, "name": "backbone"},
        ]
    return torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=settings["weight_decay"])


def resolve_warmup_steps(settings, updates_per_epoch):
    """Turn a 3-epoch warmup into optimizer steps for the dataset being trained.

    ``warmup_epochs`` matches the finished runs. A saved run that only has
    ``warmup_steps`` keeps that fixed count.
    """
    if settings.get("warmup_epochs") is not None:
        warmup_epochs = float(settings["warmup_epochs"])
        if not math.isfinite(warmup_epochs) or warmup_epochs < 0:
            raise ValueError("warmup_epochs must be finite and nonnegative.")
        if updates_per_epoch < 1:
            raise ValueError("Training requires at least one optimizer update per epoch.")
        return round(warmup_epochs * updates_per_epoch)
    return settings["warmup_steps"]


def build_rtdetr_scheduler(optimizer, settings, total_updates):
    from torch.optim.lr_scheduler import LambdaLR

    schedule = settings.get("lr_schedule", "linear")
    warmup = settings["warmup_steps"]
    minimum = float(settings.get("min_lr_ratio", 0.0))
    if schedule not in {"linear", "cosine"}:
        raise ValueError("lr_schedule must be linear or cosine.")
    if not isinstance(warmup, int) or isinstance(warmup, bool) or warmup < 0:
        raise ValueError("warmup_steps must be a nonnegative integer.")
    if total_updates < 1:
        raise ValueError("Training requires at least one optimizer update.")
    if not math.isfinite(minimum) or not 0 <= minimum <= 1:
        raise ValueError("min_lr_ratio must be between 0 and 1.")
    if schedule == "cosine" and warmup >= total_updates:
        raise ValueError("Cosine warmup_steps must be smaller than total optimizer updates.")

    def multiplier(step):
        if step < warmup:
            return float(step) / max(1, warmup)
        progress = min(1.0, max(0.0, (step - warmup) / max(1, total_updates - warmup)))
        decay = 0.5 * (1.0 + math.cos(math.pi * progress)) if schedule == "cosine" else 1.0 - progress
        return minimum + (1.0 - minimum) * decay

    # One multiplier for every group preserves their initial LR ratio throughout.
    return LambdaLR(optimizer, multiplier)
