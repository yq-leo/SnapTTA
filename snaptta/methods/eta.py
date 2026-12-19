# Efficient Test-Time Model Adaptation without Forgetting
# https://arxiv.org/abs/2204.02610
import math

import torch
from torch import nn
from torch.nn import functional as F

from snaptta import Adapter, Predictor, Protocol, State, TTAPipeline
from snaptta.adapter import Objective
from snaptta.predictor import Alignment, Selection
from .source import _source_inference
from .tent import _LastForward, _TentTarget


class ETA(TTAPipeline):
    def __init__(self, backbone, num_classes, *, alpha_entropy=0.4, d_margin=0.05, momentum=0.9,
                 lr=None, num_steps=1, mode='online', template=None, temperature=None):
        if num_steps < 1:
            raise ValueError("ETA requires at least one step")
        base = _source_inference(
            backbone, template=template, temperature=temperature
        )
        alignment = _ETAAlignment(base.alignment.metric, base.alignment.temperature)
        encoders = (base.visual_encoding, base.textual_encoding, alignment)
        predictor = Predictor(*encoders, ETASelection(alpha_entropy, d_margin))
        layers = "layer_norm"
        if any((isinstance(m, nn.BatchNorm2d) for m in backbone.visual_encoder.modules())):
            layers = "batch_norm"
        target = _TentTarget("visual_encoder", layers)
        if lr is None:
            lr = 0.00025
        opt = (torch.optim.SGD, dict(lr=lr, momentum=0.9))
        adapter = ETAAdapter(ETAObjective(alpha_entropy), target, *opt)
        inference = _LastForward(*encoders, key="eta_logits")
        state = ETAState(num_classes, momentum).to(
            next(backbone.visual_encoder.parameters()).device
        )
        super().__init__(backbone, predictor, adapter, inference, Protocol(num_steps, mode), state)


class ETAState(State):
    def __init__(self, num_classes, momentum=0.9):
        super().__init__()
        if num_classes < 1 or not 0 <= momentum <= 1:
            raise ValueError("Invalid class count or EMA momentum")
        self.momentum = momentum
        self.register_buffer("model_probs", torch.zeros(num_classes))
        self.register_buffer("initialized", torch.tensor(False))

    def get_probs(self):
        return self.model_probs if self.initialized else None

    @torch.no_grad()
    def update(self, probs):
        p = _rows(probs, self)
        if len(p):
            mean = p.to(self.model_probs).mean(0)
            if self.initialized:
                mean = self.momentum * self.model_probs + (1 - self.momentum) * mean
            self.model_probs.copy_(mean)
            self.initialized.fill_(True)


def _rows(p, state):
    if p.shape[1:] != (1, state.model_probs.numel(), 1):
        raise ValueError("ETA expects one view, one template and a fixed class count")
    return p[:, 0, :, 0]


class _ETAAlignment(Alignment):
    def forward(self, vis_feat, text_feat, state=None):
        logits = self._logits(vis_feat, text_feat, state)
        state.batch["eta_logits"] = _rows(logits, state)
        return logits.softmax(2)


def _entropy(p, state):
    if state is not None and "eta_logits" in state.batch:
        x = state.batch["eta_logits"]
        return -(x.softmax(1) * x.log_softmax(1)).sum(1)
    x = p[:, 0, :, 0]
    if x.dtype in (torch.float16, torch.bfloat16):
        x = x.float()
    return -(x * x.clamp_min(1e-30).log()).sum(1)


class ETASelection(Selection):
    def __init__(self, alpha_entropy=0.4, d_margin=0.05):
        super().__init__(axis="samples", threshold=0.0)
        self.alpha_entropy = alpha_entropy
        self.d_margin = d_margin

    @torch.no_grad()
    def compute_metric(self, probs, state=None):
        p = _rows(probs, state)
        keep = _entropy(probs, state) < self.alpha_entropy * math.log(p.size(1))
        if state.initialized:
            keep &= F.cosine_similarity(p, state.model_probs[None], dim=1).abs() < self.d_margin
        state.batch["keep"] = keep
        state.batch["selected"] = p[keep][:, None, :, None]
        return keep.float()


class ETAObjective(Objective):
    def __init__(self, alpha_entropy=0.4):
        super().__init__()
        self.alpha_entropy = alpha_entropy

    def forward(self, vis_feat, text_feat, probs, state=None):
        h = _entropy(probs, state)
        if state is not None and "eta_logits" in state.batch:
            h = h[state.batch["keep"]]
        threshold = self.alpha_entropy * math.log(probs.size(2))
        weighted = h * (1 / (h.detach() - threshold).exp())
        loss = weighted.mean()
        return loss


class ETAAdapter(Adapter):
    def forward(self, vis_feat, text_feat, probs, state=None, stage=None):
        selected = state.batch["selected"]
        super().forward(vis_feat, text_feat, probs, state, stage)
        state.update(selected)
