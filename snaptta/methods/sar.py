# Towards Stable Test-Time Adaptation in Dynamic Wild World
# https://arxiv.org/abs/2302.12400
import math

import torch
from torch import nn

from snaptta import Adapter, Predictor, Protocol, State, TTAPipeline
from snaptta.adapter import SAM, Target
from snaptta.predictor import Alignment, Selection
from .source import _source_inference
from .tent import TENTObjective, _LastForward


class SAR(TTAPipeline):
    def __init__(self, backbone, num_classes, *, alpha_entropy=0.4, rho=0.05, reset_threshold=0.2,
                 num_steps=1, mode='online', lr=0.001, template=None, temperature=None):
        if num_steps < 1 or num_classes < 1:
            raise ValueError("Invalid SAR step count or class count")
        base = _source_inference(
            backbone, template=template, temperature=temperature
        )
        alignment = _SARAlignment(base.alignment.metric, base.alignment.temperature)
        components = (base.visual_encoding, base.textual_encoding, alignment)
        selections = [
            SARSelection(-alpha_entropy * math.log(num_classes), reuse) for reuse in (False, True)
        ]
        predictor = Predictor(*components, selection=selections)
        kwargs = dict(base_optimizer=torch.optim.SGD, momentum=0.9)
        adapter = _SARAdapter(
            TENTObjective(),
            _SARTarget(),
            SAM,
            dict(rho=rho, lr=lr, **kwargs),
            update=[sar_first_update, sar_second_update],
        )
        inference = _LastForward(*components, key="first_logits")
        state = SARState(reset_threshold=reset_threshold).to(
            next(backbone.visual_encoder.parameters()).device
        )
        super().__init__(backbone, predictor, adapter, inference, Protocol(num_steps, mode), state)


class SARState(State):
    snapshot_targets = ("backbone", "optimizer")

    def __init__(self, momentum=0.9, reset_threshold=0.2):
        super().__init__()
        self.momentum = momentum
        self.reset_threshold = reset_threshold
        self.register_buffer("ema", torch.zeros((), dtype=torch.double))
        self.register_buffer("initialized", torch.tensor(False))

    @torch.no_grad()
    def update(self, loss):
        value = loss.detach().to(self.ema)
        if not torch.isfinite(value):
            return
        if self.initialized:
            value = self.momentum * self.ema + (1 - self.momentum) * value
        self.ema.copy_(value)
        self.initialized.fill_(True)

    def should_reset(self):
        return bool(self.initialized) and bool(self.ema < self.reset_threshold)

    def recover(self, optimizer=None):
        moments = None if optimizer is None else optimizer.state
        self.restore("backbone")
        self.restore("optimizer")
        if moments is not None:
            optimizer.state = optimizer.base_optimizer.state = moments


class _SARAlignment(Alignment):
    def forward(self, vis_feat, text_feat, state=None):
        logits = self._logits(vis_feat, text_feat, state)
        state.batch["full"] = logits[:, 0, :, 0]
        return logits.softmax(2)


class SARSelection(Selection):
    def __init__(self, threshold, reuse=False):
        super().__init__(axis="samples", threshold=threshold)
        self.reuse = reuse

    def forward(self, probs, state=None):
        data = state.batch
        logits = data.get("full")
        if self.reuse:
            ids = data["selected_indices"]
            if not data["sam_active"]:
                ids = ids[:0]
        else:
            data["sam_active"] = False
            ids = torch.arange(len(probs), device=probs.device)
            if logits is not None:
                data["first_logits"] = logits.detach()
        if logits is None:
            keep = super().forward(probs[ids], state=state)
        else:
            with torch.no_grad():
                x = logits
                scores = (x.softmax(1) * x.log_softmax(1)).sum(1)
                keep = torch.where(scores[ids] > self.threshold)[0]
        indices = ids[keep]
        data["selected_indices"] = indices
        if logits is not None:
            data["tent_logits"] = logits[indices]
        return indices


def sar_first_update(optimizer, loss, state=None):
    if loss is not None:
        optimizer.first_step(zero_grad=True)
        state.batch["sam_active"] = optimizer.perturbed


def sar_second_update(optimizer, loss, state=None):
    try:
        if loss is None or not optimizer.perturbed:
            return
        optimizer.second_step(zero_grad=True)
        if state.batch["selected_indices"].numel():
            state.update(loss)
        if state.should_reset():
            state.recover(optimizer)
    finally:
        optimizer.cancel_step()
        state.batch["sam_active"] = False


class _SARAdapter(Adapter):
    def forward(self, vis_feat, text_feat, probs, state=None, stage=None):
        if not len(probs) and (stage == (0,) or state.batch["sam_active"]):
            self.optimizer.zero_grad(set_to_none=True)
            loss = state.batch["tent_logits"].sum()
            loss.backward()
            self.update(loss.detach() if self._valid_gradients() else None, state, stage)
            return
        super().forward(vis_feat, text_feat, probs, state, stage)


class _SARTarget(Target):
    def __init__(self):
        super().__init__("visual_encoder", ["layer_norm", "batch_norm", "group_norm"])

    def __call__(self, backbone, predictor, state=None):
        super().__call__(backbone, predictor, state)
        tower = backbone.visual_encoder.train()
        for name, layer in tower.named_modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.track_running_stats = False
                layer.running_mean = layer.running_var = None
            if name in ("norm", "ln_post") or any(
                (k in name for k in ("layer4", "blocks.9", "blocks.10", "blocks.11", "norm."))
            ):
                layer.requires_grad_(False)
