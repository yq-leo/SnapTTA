# CLIPArTT: Adaptation of CLIP to New Domains at Test Time
# https://arxiv.org/abs/2405.00754
import math

import torch
from snaptta import Adapter, Inference, Predictor, Protocol, TTAPipeline
from snaptta.adapter import Objective
from snaptta.predictor import Alignment
from .source import _source_inference
from .tent import _TentTarget


class CLIPArTT(TTAPipeline):
    def __init__(self, backbone, *, K=3, num_steps=None, mode=None, target_temperature=0.01,
                 temperature=None, lr=0.001, template='a photo of a {}'):
        if temperature is None:
            temperature = 1 / float(backbone.logit_scale)
        objective = CLIPArTTObjective(target_temperature, temperature)
        if num_steps is None:
            num_steps = 10
        if num_steps < 1:
            raise ValueError("CLIPArTT requires at least one update")
        if mode is None:
            mode = "episodic"
        base = _source_inference(backbone, template=template)
        encoders = (base.visual_encoding, base.textual_encoding, _ClassAlignment())
        predictor = CLIPArTTPredictor(*encoders, K=K, template=template)
        target = _TentTarget("visual_encoder", "layer_norm")
        adapter = Adapter(objective, target, torch.optim.Adam, {"lr": lr, "eps": 1e-08})
        inference = _OfficialInference(*encoders)
        super().__init__(backbone, predictor, adapter, inference, Protocol(num_steps, mode))


def _unit(x):
    return x / x.norm(dim=1, keepdim=True)


class _ClassAlignment(Alignment):
    def __init__(self):
        super().__init__(temperature=0.01)

    def forward(self, vis_feat, text_feat, state=None):
        if vis_feat.size(1) != 1 or text_feat.size(1) != 1:
            raise ValueError("CLIPArTT requires single views")
        v, t = (_unit(vis_feat[:, 0]), _unit(text_feat[:, 0]))
        scores = 100 * v @ t.T
        probs = scores.softmax(1)
        state.batch["class_scores"] = scores
        state.batch["ranking"] = probs
        return probs[:, None, :, None]


class CLIPArTTPredictor(Predictor):
    def __init__(self, visual_encoding, textual_encoding, alignment, K=3,
                 template='a photo of a {}'):
        super().__init__(visual_encoding, textual_encoding, alignment)
        if type(K) is not int or K < 1 or (not isinstance(template, str)):
            raise ValueError("Expected a positive integer K and a prompt template")
        self.K, self.template = (K, template)

    def forward(self, images, texts, backbone, state=None):
        if state is None or self.K > len(texts):
            raise ValueError("CLIPArTT requires state and K <= class count")
        with torch.no_grad():
            v, t, p = self.compute(images, texts, backbone, state)
        if v.size(1) != 1 or t.shape[:2] != (len(texts), 1):
            raise ValueError("Expected one view per image and class")
        with torch.no_grad():
            idx = state.batch.get("ranking", p[:, 0, :, 0]).topk(self.K, 1).indices
            prompts = [
                self.template.format(" or ".join((texts[j] for j in row))) for row in idx.tolist()
            ]
            tokens = backbone.tokenizer(prompts).to(v.device)
            features = _unit(backbone.textual_encoder(tokens))
            state.batch.update(sample_text_feat=features.detach(), topk=idx)
        v = self.visual_encoding(images, backbone, state=state)
        return (v, t, p)


class CLIPArTTObjective(Objective):
    def __init__(self, target_temperature=0.01, temperature=0.01):
        super().__init__()
        if not all((math.isfinite(x) and x > 0 for x in (temperature, target_temperature))):
            raise ValueError("Expected finite positive temperatures")
        self.target_temperature = target_temperature
        self.temperature = temperature

    def forward(self, vis_feat, text_feat, probs, state=None):
        if state is None or "sample_text_feat" not in state.batch or vis_feat.size(1) != 1:
            raise ValueError("Expected sample-specific text and one visual view")
        v = _unit(vis_feat[:, 0])
        t = state.batch["sample_text_feat"].detach()
        if v.shape != t.shape or v.device != t.device or v.dtype != t.dtype:
            raise ValueError("Mismatched visual and auxiliary text features")
        z = (1 / self.temperature * t @ v.T).T
        sv, st = (v @ v.T, t @ t.T)
        q = ((sv + st) / 2 / self.target_temperature).softmax(-1)
        target = q.T
        state.batch.update(relational_logits=z, relational_targets=target)
        return (-target * z.log_softmax(-1)).sum(1).mean()


class _OfficialInference(Inference):
    def forward(self, images, texts, backbone, state=None):
        _, _, p = self.compute(images, texts, backbone, state)
        return p[:, 0, :, 0].topk(1, 1).indices[:, 0]
