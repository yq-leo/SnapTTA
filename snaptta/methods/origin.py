# From Inference to Adaptation: Vision-Language Model Test-Time Adaptation via a Unified Optimal Transport View
# https://arxiv.org/abs/2608.18339
import math
import torch
from torch.nn import functional as F
from snaptta import Predictor, Protocol, TTAPipeline
from snaptta.adapter import Objective
from snaptta.predictor import Alignment, Prompting, TextualEncoding
from ._shared_blocks import (
    _FrozenText, _NormTarget, _Pixels, _PreUpdateInference, _ScaledAdapter, _single_view, _unit,
)


class ORIGIN(TTAPipeline):
    def __init__(self, backbone, *, template="a photo of a {}.", freeze_text_encoder=False,
                 lr=.001, weight_decay=.01, alpha=.5, temperature=.07, text_margin=.5,
                 use_soft_targets=False, ot_mode="FGW", in_iter=5, out_iter=10,
                 text_margin_beta=0.,
                 image_pair_chunk=64, class_pair_chunk=8192, num_steps=1, mode="online"):
        if not isinstance(template, str) or num_steps < 1:
            raise ValueError("ORIGIN needs one prompt and at least one adaptation cycle")
        text = _FrozenText(template) if freeze_text_encoder else TextualEncoding(Prompting(template))
        align = ORIGINAlignment(temperature=temperature, alpha=alpha, ot_mode=ot_mode,
                                in_iter=in_iter, out_iter=out_iter, text_margin_beta=text_margin_beta,
                                normalized_text=freeze_text_encoder)
        objective = ORIGINObjective(temperature, alpha, text_margin, use_soft_targets,
                                    image_pair_chunk, class_pair_chunk)
        predictor = ORIGINPredictor(_Pixels(), text, align)
        adapter = _ScaledAdapter(objective, _NormTarget(dual=not freeze_text_encoder),
                                 torch.optim.AdamW, dict(lr=lr, weight_decay=weight_decay))
        super().__init__(backbone, predictor, adapter, _PreUpdateInference(
            predictor.visual_encoding, text, align), Protocol(num_steps, mode))


def _positive_int(*values):
    if any(type(x) is not int or x < 1 for x in values):
        raise ValueError("Expected positive integer iterations or chunk sizes")


def _softmin(x, axis, temperature):
    minimum = x.min(axis, keepdim=True).values
    weights = (-(x - minimum) / temperature).exp()
    return minimum.squeeze(axis) - temperature * weights.sum(axis).log()


class ORIGINAlignment(Alignment):
    def __init__(self, *, temperature=.07, alpha=.5, ot_mode="FGW", in_iter=5, out_iter=10,
                 text_margin_beta=0., normalized_text=False):
        super().__init__(temperature=temperature)
        if ot_mode not in ("W", "GW", "FGW"):
            raise ValueError("Expected W, GW or FGW")
        if any(not 0 <= z <= 1 for z in (alpha, text_margin_beta)):
            raise ValueError("Expected transport weights in [0, 1]")
        _positive_int(in_iter, out_iter)
        self.alpha, self.ot_mode = alpha, ot_mode
        self.in_iter, self.out_iter = in_iter, out_iter
        self.text_margin_beta = text_margin_beta
        self.normalized_text = normalized_text

    @torch.no_grad()
    def solve(self, visual, text):
        v, t = _unit(visual), text if self.normalized_text else _unit(text)
        return self._solve(v, t)

    def _solve(self, v, t):
        v, t = F.normalize(v, dim=1), F.normalize(t, dim=1)
        n, c = len(v), len(t)
        cross = (1 - v @ t.T).square()
        a, b = v.new_ones(n) / n, t.new_ones(c) / c
        if self.text_margin_beta:
            cost = cross if self.ot_mode != "GW" else (1 - v @ t.T).square()
            labels = (-cost.float()).softmax(1).argmax(1)
            freq = torch.bincount(labels, minlength=c).to(b) / n
            b = ((1 - self.text_margin_beta) * b + self.text_margin_beta * freq)
            b = b.clamp_min(torch.finfo(b.dtype).tiny)
            b = b / b.sum()
        if self.ot_mode != "W":
            dv, dt = 1 - v @ v.T, 1 - t @ t.T
            dtype = dv.dtype if self.ot_mode == "GW" else cross.dtype
        else:
            dtype = cross.dtype
        a, b = a.to(dtype), b.to(dtype)
        g = b.new_ones(c) / c
        plan = a.new_ones(n, c) / (n * c)
        eps = self.temperature
        if self.ot_mode != "W":
            constant = (dv.square() @ a[:, None] @ b.new_ones(1, c)
                        + a.new_ones(n, 1) @ b[None] @ dt.square())
        cross_weight = 1 - self.alpha if self.ot_mode == "FGW" else 1.
        gw_weight = self.alpha if self.ot_mode == "FGW" else 1.
        for _ in range(self.out_iter):
            cost = cross_weight * cross if self.ot_mode != "GW" else 0.
            if self.ot_mode != "W":
                cost = cost + 2 * gw_weight * (constant - 2 * dv @ plan @ dt.T)
            for _ in range(self.in_iter):
                f = _softmin(cost - g[None], 1, eps) + eps * a.log()
                g = _softmin(cost - f[:, None], 0, eps) + eps * b.log()
            candidate = ((f[:, None] + g[None] - cost) / eps).exp()
            plan = .05 * plan + .95 * candidate
        return plan

    def forward(self, vis_feat, text_feat, state=None):
        v, t = _single_view(vis_feat, text_feat)
        if not len(v):
            return v.new_empty(0, 1, len(t), 1)
        plan = self.solve(v, t)
        mass = plan.float().sum(1, keepdim=True)
        if not (torch.isfinite(mass) & (mass > 0)).all():
            raise ValueError("Each image needs finite positive transport mass")
        if state is not None:
            state.batch["transport"] = plan
            state.batch["pre_predictions"] = plan.argmax(1)
        return (plan.float() / mass)[:, None, :, None]


class ORIGINObjective(Objective):
    def __init__(self, temperature=.07, alpha=.5, text_margin=.5, use_soft_targets=False,
                 image_pair_chunk=64, class_pair_chunk=8192):
        super().__init__()
        if not 0 <= alpha <= 1 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Invalid relational weight or temperature")
        if not math.isfinite(text_margin):
            raise ValueError("Expected a finite margin")
        _positive_int(image_pair_chunk, class_pair_chunk)
        self.temperature, self.alpha, self.text_margin = temperature, alpha, text_margin
        self.use_soft_targets = use_soft_targets
        self.image_pair_chunk, self.class_pair_chunk = image_pair_chunk, class_pair_chunk

    def _partition(self, dv, dt):
        pieces = []
        for x in dv.flatten().split(self.image_pair_chunk):
            total = None
            for y in dt.flatten().split(self.class_pair_chunk):
                scores = -(x[:, None] - y[None]).square() / self.temperature
                block = scores.logsumexp(1)
                total = block if total is None else torch.logaddexp(total, block)
            pieces.append(total)
        return torch.cat(pieces).reshape_as(dv)

    def forward(self, vis_feat, text_feat, probs, state=None):
        visual, text = _single_view(vis_feat, text_feat, probs)
        with torch.autocast(visual.device.type, enabled=False):
            v = F.normalize(visual.float(), dim=1)
            t = F.normalize(text.float(), dim=1)
            with torch.no_grad():
                plan = state.batch["transport"].float().clamp_min(0)
                if plan.shape != (len(v), len(t)):
                    raise ValueError("Transport shape does not match features")
                plan = plan / plan.sum()
                a = plan.sum(1)
                if not (torch.isfinite(a) & (a > 0)).all():
                    raise ValueError("Invalid transport marginal")
                q = plan / a[:, None]
                if not self.use_soft_targets:
                    q = F.one_hot(q.argmax(1), len(t)).float()
                target = a[:, None] * q
                log_q = q.clamp_min(1e-30).log()
            scores = (v @ t.T - self.text_margin * q) / self.temperature
            instance = -(target * scores.log_softmax(1)).sum() + (target * log_q).sum()
            if self.alpha == 0:
                return instance
            dv, dt = 1 - v @ v.T, 1 - t @ t.T
            expected = dv.square() - 2 * dv * (q @ dt @ q.T) + q @ dt.square() @ q.T
            pair_mass = a[:, None] * a[None]
            energy = (pair_mass * expected).sum() / self.temperature
            partition = (pair_mass * self._partition(dv, dt)).sum()
            entropy = 2 * (a * (-(q * log_q).sum(1))).sum()
            return (1 - self.alpha) * instance + self.alpha * (energy + partition - entropy)


class ORIGINPredictor(Predictor):
    def compute(self, images, texts, backbone, state=None, stage=None):
        cuda = next(backbone.visual_encoder.parameters()).is_cuda
        with torch.autocast("cuda", enabled=cuda):
            if isinstance(self.textual_encoding, _FrozenText):
                v = self.visual_encoding(images, backbone, state)
                t = self.textual_encoding(texts, backbone, state)
                probs = self.alignment(v, t, state)
                return v, state.batch["class_text"], probs
            return super().compute(images, texts, backbone, state, stage)
