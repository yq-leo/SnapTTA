# Frustratingly Easy Test-Time Adaptation of Vision-Language Models
# https://arxiv.org/abs/2405.18330
import torch
import torch.nn.functional as F

from snaptta import Inference, Protocol, TTAPipeline
from snaptta.inference import ViewReduction
from snaptta.predictor import Alignment, Augmentation, VisualEncoding
from .source import _source_inference


class ZERO(TTAPipeline):
    def __init__(self, backbone, *, gamma=0.3, num_views=None, resolution=224, template=None,
                 temperature=None):
        from torchvision import transforms as T

        if num_views is None:
            num_views = 64
        if type(num_views) is not int or num_views < 1:
            raise ValueError("Expected a positive total number of views")
        reducer = ZEROViewReduction(gamma)
        base = _source_inference(
            backbone, template=template, temperature=temperature
        )
        transform = T.Compose([T.RandomResizedCrop(resolution), T.RandomHorizontalFlip()])
        augment = (
            Augmentation(transform, num_views - 1, include_original=True)
            if num_views > 1
            else Augmentation()
        )
        visual = _ZeroVisual(augment)
        alignment = _ZeroAlignment(base.alignment.temperature)
        inference = _ZeroInference(visual, base.textual_encoding, alignment, reducer)
        super().__init__(backbone, None, None, inference, Protocol(num_steps=0))


class ZEROViewReduction(ViewReduction):
    def __init__(self, gamma=0.3):
        super().__init__(reduction="vote")
        if not 0 < gamma <= 1:
            raise ValueError("Invalid ZERO configuration")
        self.gamma = gamma

    def _rank(self, probs, data):
        if "zero_logits" not in data:
            return self.compute_metric(probs.float()).argsort(dim=1, descending=True, stable=True)
        p = probs[..., 0]
        return (-(p * p.log()).sum(2)).argsort(1)

    def forward(self, probs, state=None):
        if probs.ndim != 4 or probs.size(3) != 1 or (not probs.numel()):
            raise ValueError("ZERO requires visual views and one text prototype")
        b, k, c, _ = probs.shape
        data = {} if state is None else state.batch
        order = self._rank(probs, data)
        m = max(1, int(k * self.gamma))
        raw = data.get("zero_logits")
        values = probs[..., 0] if raw is None else raw
        ranked = values.gather(1, order[..., None].expand(-1, -1, c))
        if raw is None:
            votes = F.one_hot(ranked[:, :m].argmax(-1), c).sum(1).float()
        else:
            eps = torch.finfo(raw.dtype).eps
            selected = ranked[:, :m]
            votes = (selected / eps).softmax(-1).sum(1)
        tied = votes == votes.amax(1, keepdim=True)
        for i in torch.where(tied.sum(1) > 1)[0]:
            rest = ranked[i, m:]
            predictions = rest.argmax(-1)
            hits = predictions[tied[i, predictions]]
            if len(hits):
                winner = hits[0]
            elif raw is not None and len(rest):
                fallback = rest[0].clone()
                fallback[~torch.where(tied[i])[0]] = -torch.inf
                winner = fallback.argmax()
            else:
                fallback = ranked[i, min(m, k - 1)]
                winner = fallback.masked_fill(~tied[i], -torch.inf).argmax()
            votes[i, winner] += 1
        if state is not None:
            data.update(zero_order=order, zero_votes=votes)
        return (votes / votes.sum(1, keepdim=True))[:, None, :, None]


class _ZeroAlignment(Alignment):
    def __init__(self, temperature):
        super().__init__(temperature=temperature)

    def forward(self, vis_feat, text_feat, state=None):
        if text_feat.size(1) != 1:
            raise ValueError("ZERO requires one text view")
        v = F.normalize(vis_feat, dim=-1)
        t = F.normalize(text_feat[:, 0], dim=-1)
        raw = v @ t.T
        scale = torch.tensor(self.temperature, device=raw.device, dtype=torch.float32)
        scaled = raw / scale
        state.batch.update(zero_logits=raw, scaled=scaled)
        return scaled.softmax(-1)[..., None]


class _ZeroVisual(VisualEncoding):
    def _encode_views(self, pixels, backbone):
        tower = backbone.visual_encoder
        pixels = pixels.to(tower.conv1.weight)
        return tower(pixels.flatten(0, 1)).reshape(*pixels.shape[:2], -1)

    def forward(self, images, backbone, state=None):
        groups = self.augmentation(images, state=state)
        pixels = torch.stack(
            [torch.stack([backbone.preprocess(view) for view in group]) for group in groups]
        )
        return self._encode_views(pixels, backbone)


class _ZeroInference(Inference):
    def forward(self, images, texts, backbone, state=None):
        with torch.autocast("cuda", enabled=next(backbone.visual_encoder.parameters()).is_cuda):
            _, _, probs = self.compute(images, texts, backbone, state=state)
            if probs.size(1) == 1:
                return probs[:, 0, :, 0].argmax(1)
            reduced = self.view_reduction(probs, state=state)
            votes = state.batch["zero_votes"]
            return votes.topk(min(10, votes.size(1)), dim=1).indices[:, 0]
