# BATCLIP: Bimodal Online Test-Time Adaptation for CLIP
# https://arxiv.org/abs/2412.02837
import torch
from torch.nn import functional as F

from snaptta import Inference, Predictor, Protocol, TTAPipeline
from snaptta.adapter import Objective
from snaptta.predictor import Prompting, TextualEncoding
from ._shared_blocks import (
    _ClipScores,
    _NormTarget,
    _Pixels,
    _PreUpdateInference,
    _ScaledAdapter,
    _single_view,
)


class BATCLIP(TTAPipeline):
    def __init__(self, backbone, *, timing='pre', template='a photo of a {}.', lr=0.001,
                 weight_decay=0.01, num_steps=1, mode='online', lambda_ent=1.0, lambda_i2t=1.0,
                 lambda_inter=1.0):
        if timing not in ("pre", "post"):
            raise ValueError("Unknown BATCLIP prediction timing")
        if timing == "pre" and (not num_steps):
            raise ValueError("Pre-update predictions require at least one step")
        if not isinstance(template, str):
            raise ValueError("Expected a single prompt")
        text = TextualEncoding(Prompting(template))
        visual = _Pixels()
        scores = _ClipScores(backbone.logit_scale, fixed=False)
        predictor = BATCLIPPredictor(visual, text, scores)
        adapter = _ScaledAdapter(
            BATCLIPObjective(lambda_ent, lambda_i2t, lambda_inter),
            _NormTarget(dual=True),
            torch.optim.AdamW,
            dict(lr=lr, weight_decay=weight_decay),
        )
        inference = _PreUpdateInference if timing == "pre" else Inference
        super().__init__(
            backbone, predictor, adapter, inference(visual, text, scores), Protocol(num_steps, mode)
        )


class BATCLIPObjective(Objective):
    def __init__(self, lambda_ent=1.0, lambda_i2t=1.0, lambda_inter=1.0):
        super().__init__()
        self.lambda_ent, self.lambda_i2t, self.lambda_inter = (lambda_ent, lambda_i2t, lambda_inter)

    @staticmethod
    def image_text_loss(v, t, labels, classes):
        result = 0.0
        for c in classes:
            mean = v[labels == c].mean(0).to(t.dtype)
            result = result + (mean[None] @ t[c, :, None]).mean()
        return result / len(classes)

    @staticmethod
    def inter_class_loss(v, labels, classes):
        means = []
        for c in classes:
            mean = v[labels == c].mean(0)
            norm = mean.norm()
            means.append(mean / norm.masked_fill(norm == 0, 1))
        distances = 1 - torch.stack(means) @ torch.stack(means).T
        return distances.fill_diagonal_(0).sum()

    def forward(self, vis_feat, text_feat, probs, state=None):
        v, t = _single_view(vis_feat, text_feat, probs)
        if not len(v):
            raise ValueError("BATCLIP needs a nonempty effective batch")
        batch = {} if state is None else state.batch
        p = probs[:, 0, :, 0]
        logits = batch.get("logits")
        if logits is None:
            p = p.float() if p.dtype in (torch.float16, torch.bfloat16) else p
            entropy = -(p * p.clamp_min(1e-10).log()).sum(1).mean()
            t = F.normalize(t, dim=1)
        else:
            entropy = -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()
            t = batch["normalized_text"]
            v = batch.get("raw_visual", v)
        labels = (p.detach() if logits is None else logits.detach().softmax(1)).argmax(1)
        classes = labels.unique(sorted=True).tolist()
        i2t = self.image_text_loss(v, t, labels, classes)
        inter = self.inter_class_loss(v, labels, classes)
        loss = self.lambda_ent * entropy
        loss -= self.lambda_i2t * i2t
        loss -= self.lambda_inter * inter
        return loss


class BATCLIPPredictor(Predictor):
    def compute(self, images, texts, backbone, state=None, stage=None):
        cuda = next(backbone.visual_encoder.parameters()).is_cuda
        with torch.autocast("cuda", enabled=cuda):
            return super().compute(images, texts, backbone, state, stage)

    def forward(self, images, texts, backbone, state=None, stage=None):
        result = self.compute(images, texts, backbone, state, stage)
        state.batch["pre_predictions"] = state.batch["logits"].detach().argmax(1)
        return result
