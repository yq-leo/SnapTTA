# CLIPTTA: Robust Contrastive Vision-Language Test-Time Adaptation
# https://proceedings.neurips.cc/paper_files/paper/2025/hash/67e2da8af2476c7441c881fc253042a6-Abstract-Conference.html
from copy import deepcopy
import math

import torch
from torch.nn import functional as F
from snaptta import Adapter, Inference, Predictor, Protocol, State, TTAPipeline
from snaptta.adapter import Objective, Target
from snaptta.predictor import Alignment, Prompting, TextualEncoding
from ..predictor.visual_encoding import _batch, _encode


_CLIPTTA_TEMPLATE = "a photo of a {}"


def _prototype_scores(v, t):
    visual = F.normalize(v[:, 0], dim=-1)
    text = F.normalize(F.normalize(t, dim=-1).mean(1), dim=-1)
    return (visual @ text.T).float()[:, None, :, None]


def _cliptta_inference(backbone, *, template=None, temperature=None):
    template = _CLIPTTA_TEMPLATE if template is None else template
    if not isinstance(template, str):
        raise ValueError("CLIPTTA requires one prompt template")
    backbone.eval().requires_grad_(False)
    temperature = 0.01 if temperature is None else temperature
    return Inference(
        textual_encoding=TextualEncoding(Prompting(template)),
        alignment=Alignment(_prototype_scores, temperature),
    )


class _CLIPTTATarget(Target):
    def __init__(self):
        super().__init__("visual_encoder", "layer_norm")

    def __call__(self, backbone, predictor, state=None):
        super().__call__(backbone, predictor, state)
        backbone.visual_encoder.train()


class CLIPTTA(TTAPipeline):
    def __init__(self, backbone, *, num_classes=10, num_shots=4, sample_size=40, num_steps=10,
                 mode='online', lr=0.0001, temperature=0.01, memory_logit_scale=1.0, beta_tta=1.0,
                 beta_reg=1.0, template='a photo of a {}'):
        inference = _cliptta_inference(
            backbone, template=template, temperature=temperature
        )
        state = CLIPTTAState(num_classes, num_shots, sample_size)
        predictor = CLIPTTAPredictor(
            inference.visual_encoding,
            inference.textual_encoding,
            inference.alignment,
            memory_logit_scale,
        )
        objective = CLIPTTAObjective(beta_tta, beta_reg, temperature)
        target = _CLIPTTATarget()
        adapter = Adapter(objective, target, torch.optim.Adam, {"lr": lr, "eps": 1e-06})
        super().__init__(backbone, predictor, adapter, inference, Protocol(num_steps, mode), state)


class CLIPTTAState(State):
    def __init__(self, num_classes, num_shots=4, sample_size=40):
        super().__init__()
        if any((type(n) is not int or n <= 0 for n in (num_classes, num_shots, sample_size))):
            raise ValueError("Expected positive integer memory dimensions")
        self.num_classes, self.num_shots = (num_classes, num_shots)
        self.sample_size = min(sample_size, num_classes * num_shots)
        self.memory = {}

    @torch.no_grad()
    def update(self, images, preds, confidence):
        if preds.shape != confidence.shape or preds.shape != (len(images),):
            raise ValueError("Expected one label and confidence per image")
        preds = preds.cpu()
        if torch.any((preds < 0) | (preds >= self.num_classes)):
            raise ValueError("Invalid memory class")
        images, confidence = (images.detach().cpu(), confidence.detach().float().cpu())
        for label in range(self.num_classes):
            mask = preds == label
            if not mask.any():
                continue
            pixels, scores = (images[mask], confidence[mask])
            if label in self.memory:
                old, previous = self.memory[label]
                pixels = torch.cat([old, pixels])
                scores = torch.cat([previous, scores])
            if len(scores) > self.num_shots:
                scores, indices = scores.topk(self.num_shots)
                pixels = pixels[indices]
            self.memory[label] = (pixels, scores)

    def sample(self):
        quota = max(1, self.sample_size // self.num_classes)
        groups = []
        for label in sorted(self.memory):
            images, _ = self.memory[label]
            if len(images) > quota:
                idx = torch.randperm(len(images), dtype=torch.int32, device="cpu")[:quota]
                images = images[idx.long()]
            groups.append(images)
        return torch.cat(groups) if groups else None

    def get_extra_state(self):
        return self.memory

    def set_extra_state(self, state):
        self.memory = deepcopy(state)


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True)


class CLIPTTAPredictor(Predictor):
    def __init__(self, visual_encoding, textual_encoding, alignment, memory_logit_scale=1.0):
        super().__init__(visual_encoding, textual_encoding, alignment)
        if not math.isfinite(memory_logit_scale) or memory_logit_scale <= 0:
            raise ValueError("Memory scale must be positive")
        self.memory_logit_scale = memory_logit_scale

    def _features(self, pixels, texts, backbone, state):
        v = _encode(backbone.visual_encoder, pixels, [[None]] * len(pixels), pixels=True)
        t = self.textual_encoding(texts, backbone, state=state)
        if t.size(1) != 1 or self.visual_encoding.augmentation is not None:
            raise ValueError("CLIPTTA requires one view per image and class")
        visual = _unit(v[:, 0])
        prototypes = _unit(_unit(t).mean(1))
        logits = (visual @ prototypes.T).float()
        probs = (logits * (1 / self.alignment.temperature) + 1e-06).softmax(1)
        return ((v, t, probs[:, None, :, None]), (visual, prototypes, logits))

    def forward(self, images, texts, backbone, state=None):
        if state is None or len(texts) != state.num_classes:
            raise ValueError("Memory and vocabulary sizes must agree")
        data = state.batch
        if "pixels" not in data:
            data["pixels"] = torch.stack([backbone.preprocess(x) for x in _batch(images)]).detach()
        current, data["current"] = self._features(data["pixels"], texts, backbone, state)
        if not data.get("memory_updated"):
            with torch.no_grad():
                logits = data["current"][2]
                labels = logits.topk(1, 1).indices[:, 0]
                scores = (self.memory_logit_scale * logits).softmax(1).amax(1)
                state.update(data["pixels"], labels, scores)
                data["memory_updated"] = True
        replay = state.sample()
        data["memory_features"], data["replay"] = self._features(replay, texts, backbone, state)
        return current


class CLIPTTAObjective(Objective):
    def __init__(self, beta_tta=1.0, beta_reg=1.0, temperature=0.01):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Temperature must be positive")
        self.beta_tta, self.beta_reg, self.temperature = (beta_tta, beta_reg, temperature)

    def _terms(self, features, prepared=None):
        v, t, probs = features
        if prepared is None:
            visual, prototypes = (_unit(v[:, 0]), _unit(_unit(t).mean(1)))
            logits = visual @ prototypes.T
        else:
            visual, prototypes, logits = prepared
        pseudo = logits.topk(1, 1).indices[:, 0]
        scores = 1 / self.temperature * visual @ prototypes[pseudo].T

        def entropy(x):
            return -((x + 1e-06).softmax(1) * (x + 1e-06).log_softmax(1)).sum(1).mean()

        contrastive = entropy(scores)
        marginal = probs[:, 0, :, 0].mean(0)
        regularizer = -(marginal * (marginal + 1e-06).log()).sum()
        return (contrastive, regularizer)

    def forward(self, vis_feat, text_feat, probs, state=None):
        data = state.batch if state is not None else {}
        tta, reg = self._terms((vis_feat, text_feat, probs), data.get("current"))
        if data.get("memory_features") is not None:
            extra, diversity = self._terms(data["memory_features"], data.get("replay"))
            tta, reg = (tta + extra, reg + diversity)
        return self.beta_tta * tta - self.beta_reg * reg
