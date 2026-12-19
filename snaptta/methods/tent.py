# Tent: Fully Test-time Adaptation by Entropy Minimization
# https://arxiv.org/abs/2006.10726
import torch
from torch import nn

from snaptta import Adapter, Inference, Predictor, Protocol, TTAPipeline
from snaptta.adapter import Objective, Target
from .source import _source_inference


class TENT(TTAPipeline):
    def __init__(self, backbone, *, num_steps=None, mode='online', lr=0.001, dual=False,
                 template=None, temperature=None):
        components = _source_inference(
            backbone, template=template, temperature=temperature
        )
        if num_steps is None:
            num_steps = 1
        if num_steps == 0:
            raise ValueError("TENT needs at least one step")
        module = ["visual_encoder", "textual_encoder"] if dual else "visual_encoder"
        layers = "layer_norm"
        if any((isinstance(m, nn.BatchNorm2d) for m in backbone.visual_encoder.modules())):
            layers = "batch_norm"
        adapter = Adapter(
            TENTObjective(),
            _TentTarget(module, layers),
            torch.optim.Adam,
            {"lr": lr, "eps": 1e-08},
        )
        predictor = _TentPredictor(components)
        inference = _LastForward(
            components.visual_encoding, components.textual_encoding, components.alignment
        )
        super().__init__(backbone, predictor, adapter, inference, Protocol(num_steps, mode))


class TENTObjective(Objective):
    def forward(self, vis_feat, text_feat, probs, state=None):
        logits = None if state is None else state.batch.get("tent_logits")
        if logits is None:
            p = probs.float() if probs.dtype in (torch.float16, torch.bfloat16) else probs
            return -(p * p.clamp_min(1e-08).log()).sum(2).mean()
        x = logits
        loss = -(x.softmax(1) * x.log_softmax(1)).sum(1).mean()
        return loss


class _TentTarget(Target):
    def __call__(self, backbone, predictor, state=None):
        super().__call__(backbone, predictor, state)
        tower = backbone.visual_encoder
        if self.layers == "batch_norm":
            tower.train()
            for layer in tower.modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.track_running_stats = False
                    layer.running_mean = layer.running_var = None


class _TentPredictor(Predictor):
    def __init__(self, inference):
        super().__init__(inference.visual_encoding, inference.textual_encoding, inference.alignment)

    def compute(self, images, texts, backbone, state=None):
        t = self.textual_encoding(texts, backbone, state=state)
        v = self.visual_encoding(images, backbone, state=state)
        logits = self.alignment._logits(v, t, state=state)[:, 0, :, 0]
        state.batch["tent_logits"] = logits
        return (v, t, logits.softmax(1)[:, None, :, None])


class _LastForward(Inference):
    def __init__(self, *args, key='tent_logits'):
        super().__init__(*args)
        self.key = key

    def forward(self, images, texts, backbone, state=None):
        return state.batch[self.key].argmax(1)
