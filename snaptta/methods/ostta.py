# Towards Open-Set Test-Time Adaptation Utilizing the Wisdom of Crowds in Entropy Minimization
# https://arxiv.org/abs/2308.06879
from copy import deepcopy
import math
from types import SimpleNamespace

import torch
from snaptta import Adapter, Predictor, Protocol, TTAPipeline
from snaptta.adapter import Objective
from .cliptta import _CLIPTTATarget, _cliptta_inference, _prototype_scores


class OSTTA(TTAPipeline):
    def __init__(self, backbone, *, margin=None, beta_tta=1.0, beta_reg=None, num_steps=1,
                 mode='online', lr=0.001, template=None, temperature=None):
        if num_steps < 1:
            raise ValueError("OSTTA requires at least one step")
        objective = OSTTAObjective(margin=margin, beta_tta=beta_tta, beta_reg=beta_reg)
        base = _cliptta_inference(
            backbone, template=template, temperature=temperature
        )
        encoders = (base.visual_encoding, base.textual_encoding, base.alignment)
        frozen = deepcopy(backbone.visual_encoder)
        predictor = OSTTAPredictor(frozen, *encoders)
        target = _CLIPTTATarget()
        adapter = Adapter(objective, target, torch.optim.Adam, {"lr": lr, "eps": 1e-06})
        inference = base
        super().__init__(backbone, predictor, adapter, inference, Protocol(num_steps, mode))


def _entropy(x: torch.Tensor) -> torch.Tensor:
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


def _diversity(x: torch.Tensor) -> torch.Tensor:
    p = x.softmax(1).mean(0)
    return -(p * torch.log(p)).sum()


class OSTTAPredictor(Predictor):
    def __init__(self, model0, visual_encoding, textual_encoding, alignment):
        super().__init__(visual_encoding, textual_encoding, alignment)
        self.model0 = model0.requires_grad_(False).eval()

    def train(self, mode=True):
        super().train(mode)
        self.model0.eval()
        return self

    def forward(self, images, texts, backbone, state=None):
        if state is None or self.model0 is backbone.visual_encoder:
            raise ValueError("OSTTA requires state and a separate reference encoder")
        self.model0.eval()
        with torch.no_grad():
            frozen = SimpleNamespace(visual_encoder=self.model0, preprocess=backbone.preprocess)
            v0 = self.visual_encoding(images, frozen, state=state)
            t = self.textual_encoding(texts, backbone, state=state)
            if v0.size(1) != 1 or t.size(1) != 1:
                raise ValueError("OSTTA requires one view per image and class")
            z0 = self.alignment._logits(v0, t, state=state)[:, 0, :, 0]
            confidence, labels = z0.softmax(1).max(1)
        v = self.visual_encoding(images, backbone, state=state)
        if self.alignment.metric is _prototype_scores:
            raw = self.alignment.similarity(v, t, state)[:, 0, :, 0]
            scale = 1 / self.alignment.temperature
            state.batch.update(ostta_raw=raw, ostta_scale=scale)
            z = scale * raw
        else:
            z = self.alignment._logits(v, t, state=state)[:, 0, :, 0]
        state.batch.update(confidence0=confidence, preds0=labels, ostta_logits=z, frozen_logits=z0)
        return (v, t, z.softmax(1)[:, None, :, None])


class OSTTAObjective(Objective):
    def __init__(self, *, margin=None, beta_tta=1.0, beta_reg=None):
        super().__init__()
        self.margin = 0.4 if margin is None else margin
        self.beta_tta = beta_tta
        self.beta_reg = 0.1 if beta_reg is None else beta_reg
        if not all((math.isfinite(x) for x in (self.margin, self.beta_tta, self.beta_reg))):
            raise ValueError("Expected finite OSTTA settings")

    def forward(self, vis_feat, text_feat, probs, state=None):
        if (
            state is None
            or probs.ndim != 4
            or (not probs.numel())
            or (probs.size(1) != 1)
            or (probs.size(3) != 1)
        ):
            raise ValueError("Expected state and nonempty single-view probabilities")
        data = state.batch
        p = probs[:, 0, :, 0]
        labels = data["preds0"].to(p.device)
        baseline = data["confidence0"].to(p)
        if labels.shape != (len(p),) or baseline.shape != labels.shape:
            raise ValueError("Expected aligned original predictions")
        with torch.no_grad():
            delta = p.gather(1, labels[:, None]).flatten() - baseline
            mask = delta >= self.margin
        data.update(improvement=delta, mask=mask)
        eps = 1e-06
        if "ostta_logits" in data:
            x = data["ostta_logits"]
            entropy = -((x + eps).softmax(1) * (x + eps).log_softmax(1)).sum(1)
            if "ostta_raw" in data:
                x = data["ostta_scale"] * data["ostta_raw"]
            marginal = (x + eps).softmax(1).mean(0)
            diversity = -(marginal * (marginal + eps).log()).sum()
        else:
            p = p.float()
            entropy = -(p * p.clamp_min(1e-30).log()).sum(1)
            marginal = p.mean(0)
            diversity = -(marginal * (marginal + eps).clamp_min(1e-30).log()).sum()
        if mask.any():
            selected = entropy[mask].mean()
        else:
            selected = entropy.mean()
        return self.beta_tta * selected - self.beta_reg * diversity
