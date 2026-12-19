# Unified Entropy Optimization for Open-Set Test-Time Adaptation
# https://arxiv.org/abs/2404.06065
from copy import deepcopy
import math
from types import SimpleNamespace

import torch
from torch import nn
import torch.nn.functional as F

from snaptta import Adapter, Predictor, Protocol, TTAPipeline
from snaptta.adapter import Objective
from .ostta import _diversity, _entropy
from .source import _source_inference
from .tent import _LastForward, _TentTarget


class UniEnt(TTAPipeline):
    def __init__(self, backbone, *, variant='original', num_steps=None, mode='online', lr=None,
                 template=None, temperature=None, **loss_options):
        base = _source_inference(
            backbone, template=template, temperature=temperature
        )
        encoders = (base.visual_encoding, base.textual_encoding, base.alignment)
        objective = UniEntObjective(
            variant=variant, temperature=base.alignment.temperature, **loss_options
        )
        layers = "layer_norm"
        frozen = state = None
        frozen = deepcopy(backbone.visual_encoder).requires_grad_(False).eval()
        if any((isinstance(m, nn.BatchNorm2d) for m in frozen.modules())):
            layers = "batch_norm"
            for m in frozen.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.track_running_stats = False
                    m.running_mean = m.running_var = None
            if isinstance(getattr(frozen, "fc", None), nn.Linear):
                frozen.fc = nn.Identity()
        predictor = _UniEntPredictor(encoders, frozen)
        if num_steps is None:
            num_steps = 1
        if num_steps < 1:
            raise ValueError("Expected at least one adaptation step")
        if lr is None:
            lr = 0.001
        target = _TentTarget("visual_encoder", layers)
        adapter = Adapter(objective, target, torch.optim.Adam, {"lr": lr, "eps": 1e-08})
        inference = _LastForward(*encoders, key="unient_logits")
        super().__init__(backbone, predictor, adapter, inference, Protocol(num_steps, mode), state)


class _UniEntPredictor(Predictor):
    def __init__(self, encoders, frozen):
        super().__init__(*encoders)
        self.frozen = frozen

    def compute(self, images, texts, backbone, state=None):
        v = self.visual_encoding(images, backbone, state=state)
        t = self.textual_encoding(texts, backbone, state=state)
        data = state.batch
        z = self.alignment._logits(v, t, state=state)[:, 0, :, 0]
        data["unient_logits"] = z
        with torch.no_grad():
            self.frozen.eval()
            encoder = SimpleNamespace(visual_encoder=self.frozen, preprocess=backbone.preprocess)
            features = self.visual_encoding(images, encoder, state=state)
            weights = F.normalize(t[:, 0], dim=-1)
            if isinstance(getattr(self.frozen, "fc", None), nn.Identity) and isinstance(
                backbone.visual_encoder.fc, nn.Linear
            ):
                weights = backbone.visual_encoder.fc.weight
            data["confidence"] = F.cosine_similarity(features, weights, dim=2).max(1).values
        return (v, t, z.softmax(1)[:, None, :, None])


class UniEntObjective(Objective):
    def __init__(self, *, variant='original', beta_tta=1.0, beta_reg=None, beta_ood=None,
                 use_ood_loss=None, temperature=0.01):
        super().__init__()
        if variant not in ("original", "plus"):
            raise ValueError("Unknown UniEnt variant")
        self.variant = variant
        self.beta_tta = beta_tta
        self.beta_reg = 0.5 if beta_reg is None else beta_reg
        self.beta_ood = 0.5 if beta_ood is None else beta_ood
        self.use_ood_loss = True if use_ood_loss is None else use_ood_loss
        if temperature <= 0 or not all(
            map(math.isfinite, (temperature, beta_tta, self.beta_reg, self.beta_ood))
        ):
            raise ValueError("Expected finite settings and positive temperature")

    @torch.no_grad()
    def compute_weights(self, confidence):
        from sklearn.mixture import GaussianMixture

        if confidence.ndim != 1 or not confidence.numel() or (not confidence.isfinite().all()):
            raise ValueError("Expected nonempty finite confidence vector")
        lower, upper = (confidence.min(), confidence.max())
        if upper - lower <= 1e-08:
            return (torch.ones_like(confidence), torch.zeros_like(confidence))
        scores = (1 - (confidence - lower) / (upper - lower)).cpu().numpy()[:, None]
        mixture = GaussianMixture(n_components=2).fit(scores)
        hard = self.variant == "original"
        weight = mixture.predict(scores) if hard else mixture.predict_proba(scores)
        if mixture.means_[0, 0] >= mixture.means_[1, 0]:
            weight = 1 - weight
        weight = torch.from_numpy(weight).to(confidence.device)
        if hard:
            return (weight == 0, weight == 1)
        return (weight[:, 0], weight[:, 1])

    def forward(self, vis_feat, text_feat, probs, state=None):
        if (
            probs.ndim != 4
            or not probs.numel()
            or probs.shape[1::2] != (1, 1)
            or (vis_feat.shape[:2] != probs.shape[:2])
            or (text_feat.shape[:2] != probs.shape[2:])
            or (not probs.isfinite().all())
        ):
            raise ValueError("Expected finite nonempty single-view features and probabilities")
        data = state.batch if state is not None else {}
        if "confidence" not in data or "unient_logits" not in data:
            raise ValueError("Original UniEnt requires frozen confidence and current logits")
        confidence = data["confidence"]
        z = data["unient_logits"]
        term = entropy = _entropy(z)
        diversity = _diversity(z)
        known, unknown = self.compute_weights(confidence)
        data.update(confidence=confidence, weight_id=known, weight_ood=unknown)
        if self.variant == "original":

            def reduce(x, mask):
                return x[mask.bool()].mean() if mask.any() else x.sum() * 0

        else:

            def reduce(x, mask):
                return (x * mask).mean()

        tta = reduce(term, known)
        ood = reduce(entropy, unknown) if self.use_ood_loss else 0.0
        loss = self.beta_tta * tta
        return loss - self.beta_ood * ood - self.beta_reg * diversity
