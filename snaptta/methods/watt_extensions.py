# CLIPTTA: Robust Contrastive Vision-Language Test-Time Adaptation
# https://proceedings.neurips.cc/paper_files/paper/2025/hash/67e2da8af2476c7441c881fc253042a6-Abstract-Conference.html
import torch
from torch import nn
from torch.nn import functional as F
from snaptta import Adapter, Inference, Protocol, TTAPipeline
from snaptta.adapter import Target
from snaptta.predictor import Prompting, TextualEncoding
from ..predictor.visual_encoding import _encode
from .cliptta import _CLIPTTA_TEMPLATE
from .watt import (WATTObjective, WATTPredictor, WATTState, _Pixels, _WeightAverageUpdate,
                   _unit, _validate_schedule)


class WATTOtsu(TTAPipeline):

    def __init__(self, backbone, *, alpha=.5, update_alpha=False, gamma=.005,
                 beta_tta=1., beta_reg=.1, beta_ood=.1, **kwargs):
        objective = WATTOtsuObjective(beta_tta, beta_reg, beta_ood, gamma)
        predictor, adapter, inference, protocol = _extension_components(
            backbone, WATTOtsuPredictor, objective, **kwargs)
        state = WATTOtsuState(alpha, update_alpha).to(next(backbone.visual_encoder.parameters()).device)
        if update_alpha:
            adapter.target = _AlphaTarget("visual_encoder", "layer_norm")
        super().__init__(backbone, predictor, adapter, inference, protocol, state)


class WATTUniEnt(TTAPipeline):

    def __init__(self, backbone, *, reference_component=True, beta_tta=1., beta_reg=.1,
                 beta_ood=.1, **kwargs):
        objective = WATTUniEntObjective(beta_tta, beta_reg, beta_ood, reference_component)
        components = _extension_components(
            backbone, _ConfidencePredictor, objective, **kwargs)
        super().__init__(backbone, *components, state=WATTState())


class WATTOtsuState(WATTState):
    def __init__(self, alpha=.5, update_alpha=False):
        super().__init__()
        self.update_alpha = update_alpha
        value = torch.tensor([float(alpha)])
        if update_alpha:
            self.alpha = nn.Parameter(value)
        else:
            self.register_buffer("alpha", value)


class _ConfidencePredictor(WATTPredictor):
    def forward(self, images, texts, backbone, state=None, stage=None):
        text = self._begin(texts, backbone, state, stage)
        data = state.batch
        if "working" in data:
            x = data["working"]
            if not len(x):
                return (text.new_empty(0, 1, text.size(1)), text[:, None],
                        text.new_empty(0, 1, len(text), 1))
            raw = _encode(backbone.visual_encoder, x, [[None]] * len(x), pixels=True)
        else:
            raw = self.visual_encoding(images, backbone, state)
        visual = _unit(raw[:, 0])
        logits = (visual @ text.T).float()
        probs = logits.softmax(1)
        data.update(logits=logits, scores=probs.max(1).values, visual=visual,
                    labels=probs.topk(1, dim=1).indices[:, 0])
        return raw, text[:, None], probs[:, None, :, None]


class WATTOtsuPredictor(_ConfidencePredictor):
    def forward(self, images, texts, backbone, state=None, stage=None):
        raw, text, probs = super().forward(images, texts, backbone, state, stage)
        if not len(raw):
            return raw, text, probs
        data = state.batch
        scores = data["scores"].detach()
        if state.update_alpha:
            threshold = state.alpha.detach()
        elif scores.min() == scores.max():
            threshold = scores[0]
        else:
            from skimage.filters import threshold_otsu
            threshold = threshold_otsu(scores.cpu().numpy())
        mask = scores > threshold
        pixels = data.get("working", data["pixels"])
        selected = pixels[mask.to(pixels.device)]
        data["working"] = selected
        data["id_text"] = text[data["labels"][mask], 0]
        data["id_visual"] = (_encode(backbone.visual_encoder, selected, [[None]] * len(selected),
                                     pixels=True)[:, 0] if len(selected) else raw[:0, 0])
        return raw, text, probs


class _ConfidenceObjective(WATTObjective):
    def __init__(self, beta_tta, beta_reg, beta_ood):
        super().__init__()
        self.beta_tta, self.beta_reg, self.beta_ood = beta_tta, beta_reg, beta_ood

    def _relational(self, v, text, scale=None):
        logits = 1 / self.temperature * v @ text.T
        targets = ((v @ v.T + text @ text.T) / 2 / self.target_temperature).softmax(-1)
        return F.cross_entropy(logits.T, targets.T)

    def _regularizer(self, scaled):
        marginal = (scaled + 1e-6).softmax(1).mean(0)
        return -(marginal * (marginal + 1e-6).log()).sum()


class WATTOtsuObjective(_ConfidenceObjective):
    def __init__(self, beta_tta=1., beta_reg=.1, beta_ood=.1, gamma=.005):
        super().__init__(beta_tta, beta_reg, beta_ood)
        if not gamma > 0:
            raise ValueError("Expected positive Otsu softness")
        self.gamma = gamma

    def forward(self, vis_feat, text_feat, probs, state=None):
        data = state.batch
        scores = data["scores"]
        w = torch.sigmoid((scores - state.alpha) / self.gamma)
        inside = torch.dot(w, scores) / w.sum().clamp_min(1e-8)
        outside = torch.dot(1-w, scores) / (1-w).sum().clamp_min(1e-8)
        separation = -w.mean() * (1-w).mean() * (inside-outside).square()
        reg = self._regularizer(data["logits"] / self.temperature)
        selected = data["id_visual"]
        relational = (self.relational_loss(selected, data["id_text"], normalized=True)
                      if len(selected) else scores.new_zeros(()))
        return self.beta_tta * relational - self.beta_reg * reg + self.beta_ood * separation


class WATTUniEntObjective(_ConfidenceObjective):
    def __init__(self, beta_tta=1., beta_reg=.1, beta_ood=.1, reference_component=True):
        super().__init__(beta_tta, beta_reg, beta_ood)
        self.reference_component = reference_component

    @torch.no_grad()
    def compute_ood_weights(self, scores):
        from sklearn.mixture import GaussianMixture
        if not torch.isfinite(scores).all():
            raise ValueError("Nonfinite WATT confidence scores")
        if len(scores) < 2 or scores.max()-scores.min() < 1e-8:
            return torch.zeros_like(scores)
        x = scores.detach().cpu().numpy().reshape(-1, 1)
        mixture = GaussianMixture(n_components=2).fit(x)
        posterior = mixture.predict_proba(x)[:, 1]
        if bool(mixture.means_[0, 0] < mixture.means_[1, 0]) != self.reference_component:
            posterior = 1 - posterior
        return torch.from_numpy(posterior).to(scores.device)

    def forward(self, vis_feat, text_feat, probs, state=None):
        data = state.batch
        scaled = data["logits"] / self.temperature
        reg = self._regularizer(scaled)
        weights = self.compute_ood_weights(data["scores"])
        z = scaled + 1e-6
        entropy = -(z.softmax(1) * z.log_softmax(1)).sum(1)
        relational = self._relational(data["visual"], text_feat[data["labels"], 0])
        return self.beta_tta * relational - self.beta_reg * reg - self.beta_ood * (weights * entropy).mean()


class _AlphaTarget(Target):
    def __call__(self, backbone, predictor, state=None):
        super().__call__(backbone, predictor, state)
        state.alpha.requires_grad_(True)


class _TemplateText(TextualEncoding):
    def __init__(self, templates):
        super().__init__(Prompting(list(templates)))

    def forward(self, texts, backbone, state=None):
        groups = self.prompting(texts, state=state)
        return torch.stack([
            _encode(backbone.textual_encoder, backbone.tokenizer(list(column)),
                    [[None]] * len(texts))[:, 0]
            for column in zip(*groups)
        ], 1)


class _ExtensionInference(Inference):
    def forward(self, images, texts, backbone, state=None):
        v = _unit(self.visual_encoding(images, backbone, state)[:, 0])
        raw = self.textual_encoding(texts, backbone, state)
        prototypes = torch.stack([_unit(group.mean(0)) for group in _unit(raw)])
        return (v @ prototypes.T).float().argmax(1)


def _extension_components(backbone, predictor_cls, objective, *, avg_type=None, templates=None,
                          inference_templates=None, reps=None, meta_reps=None, lr=None, mode=None):
    templates = (_CLIPTTA_TEMPLATE,) if templates is None else templates
    inference_templates = templates if inference_templates is None else inference_templates
    reps = 5 if reps is None else reps
    meta_reps = 2 if meta_reps is None else meta_reps
    avg_type = "parallel" if avg_type is None else avg_type
    mode = "online" if mode is None else mode
    lr = 0.001 if lr is None else lr
    _validate_schedule(reps, meta_reps, templates, inference_templates)
    backbone.eval().requires_grad_(False)
    visual = _Pixels()
    predictor = predictor_cls(visual, _TemplateText(templates), len(templates), reps)
    update = _WeightAverageUpdate(len(templates), reps, avg_type)
    adapter = Adapter(
        objective, Target("visual_encoder", "layer_norm"), torch.optim.Adam,
        dict(lr=lr, eps=1e-6), update=[[update] * reps],
    )
    inference = _ExtensionInference(visual, _TemplateText(inference_templates))
    return predictor, adapter, inference, Protocol(meta_reps, mode)
