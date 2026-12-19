# Semantic Anchor Transport: Robust Test-Time Adaptation for Vision-Language Models
# https://arxiv.org/abs/2411.17002
import math
import torch
from torch.nn import functional as F
from snaptta import Adapter, Inference, Predictor, Protocol, State, TTAPipeline
from snaptta.adapter import Objective, Target
from snaptta.predictor import Alignment
from ._shared_blocks import _ClassText, _Pixels, _single_view, _unit


class SAT(TTAPipeline):
    def __init__(self, backbone, *, templates=None, num_templates=None,
                 temperature=.01, epsilon=.7, num_iters=3, lr=.0001, weight_decay=.01,
                 num_steps=1, mode="online"):
        if templates is None:
            templates = _TEMPLATES
        if isinstance(templates, str):
            templates = [templates]
        n = len(templates) if num_templates is None else num_templates
        if type(n) is not int or not 1 <= n <= len(templates):
            raise ValueError("Expected at least one and at most all supplied prompts")
        visual = _Pixels(amp=False)
        text = _ClassText(templates)
        head = _SATHead(temperature=1 / float(backbone.logit_scale))
        adapter = Adapter(SATObjective(temperature, epsilon, num_iters),
                          Target("visual_encoder", "layer_norm"), torch.optim.AdamW,
                          dict(lr=lr, weight_decay=weight_decay),
                          update=[True] * (n - 1) + [_last_template])
        super().__init__(backbone, SATPredictor(visual, text, head), adapter,
                         _SATInference(visual, text, head), Protocol(num_steps, mode), SATState())


_TEMPLATES = (
    "itap of a {}.", "a bad photo of the {}.", "a origami {}.",
    "a photo of the large {}.", "a {} in a video game.", "art of the {}.",
    "a photo of the small {}.", "a photo of {}.",
)


class SATState(State):
    def __init__(self):
        super().__init__()
        self.register_buffer("averaged_head", torch.tensor(False))


class _SATHead(Alignment):
    def _logits(self, vis_feat, text_feat, state=None):
        v, t = _single_view(vis_feat, text_feat)
        v = _unit(v)
        scores = (v @ _unit(t).T) * (1 / self.temperature)
        if state is not None:
            state.batch.update(features=v, logits=scores)
        return scores[:, None, :, None]


class SATPredictor(Predictor):
    def forward(self, images, texts, backbone, state=None, stage=None):
        i = stage[0] if stage else 0
        v = self.visual_encoding(images, backbone, state)
        t = self.textual_encoding(texts, backbone, state)
        head = t.mean(1) if state.averaged_head else t[:, 0]
        state.batch["anchor"] = t[:, i].detach()
        probs = self.alignment(v, head[:, None], state)
        return v, head[:, None], probs


class SATObjective(Objective):
    def __init__(self, temperature=.01, epsilon=.7, num_iters=3):
        super().__init__()
        if (not all(math.isfinite(k) and k > 0 for k in (temperature, epsilon))
                or type(num_iters) is not int or num_iters < 1):
            raise ValueError("Expected positive SAT temperature, epsilon and iteration count")
        self.temperature, self.epsilon, self.num_iters = temperature, epsilon, num_iters

    def sinkhorn(self, similarities):
        scaled = similarities.float() / self.epsilon
        maximum = scaled.amax(1, keepdim=True).detach()
        shift = torch.where((maximum > 80) | (maximum < -80), maximum, 0.)
        q = (scaled - shift).exp().T
        q = q / q.sum(0, keepdim=True)
        k, b = q.shape
        rows, cols = q.new_ones(k) / k, q.new_ones(b) / b
        for _ in range(self.num_iters):
            q = q * (rows / (q.sum(1) + 1e-8))[:, None]
            q = q * (cols / (q.sum(0) + 1e-8))[None, :]
        return (q / q.sum(0, keepdim=True)).T

    def forward(self, vis_feat, text_feat, probs, state=None):
        anchors = F.normalize(state.batch["anchor"].float(), dim=1)
        similarity = state.batch["features"].float() @ anchors.T / self.temperature
        codes = self.sinkhorn(similarity)
        log_probs = state.batch["logits"].float().log_softmax(1)
        return -(codes * log_probs).sum(1).mean()


def _last_template(optimizer, loss, state=None):
    if loss is not None:
        optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    state.averaged_head.fill_(True)


class _SATInference(Inference):
    def compute(self, images, texts, backbone, state=None, stage=None):
        v = self.visual_encoding(images, backbone, state)
        t = self.textual_encoding(texts, backbone, state).mean(1, keepdim=True)
        return v, t, self.alignment(v, t, state)
