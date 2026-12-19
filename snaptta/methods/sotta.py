# SoTTA: Robust Test-Time Adaptation on Noisy Data Streams
# https://arxiv.org/abs/2310.10074
from copy import deepcopy
import math
import random

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from snaptta import Adapter, Predictor, Protocol, State, TTAPipeline
from snaptta.adapter import Objective, SAM, Target, sam_first_update, sam_second_update
from ..predictor.visual_encoding import _batch, _encode
from .source import _source_inference
from .tent import _LastForward


class SoTTA(TTAPipeline):
    def __init__(self, backbone, num_classes=10, *, capacity=64, high_threshold=None,
                 memory_logit_scale=None, update_every=64, use_sam=None, rho=0.05, num_steps=1,
                 mode='online', lr=0.001, template=None, temperature=None):
        if num_steps < 1:
            raise ValueError("Expected at least one step")
        if high_threshold is None:
            high_threshold = 0.99
        if use_sam is None:
            use_sam = True
        base = _source_inference(
            backbone, template=template, temperature=temperature
        )
        encoders = (base.visual_encoding, base.textual_encoding, base.alignment)
        predictor = SoTTAPredictor(
            *encoders, memory_logit_scale=memory_logit_scale, update_every=update_every
        )
        target = _SoTTATarget("visual_encoder", ["layer_norm", "batch_norm"])
        kwargs = dict(lr=lr, eps=1e-08)
        if use_sam:
            kwargs.update(base_optimizer=torch.optim.Adam, rho=rho)
        adapter = Adapter(
            _Entropy(),
            target,
            SAM if use_sam else torch.optim.Adam,
            kwargs,
            update=[sam_first_update, sam_second_update] if use_sam else True,
        )
        inference = _LastForward(*encoders, key="predictions")
        super().__init__(
            backbone,
            predictor,
            adapter,
            inference,
            Protocol(num_steps, mode),
            SoTTAState(num_classes, capacity, high_threshold),
        )

    def _cycle(self, images, texts):
        if "predictions" in self.state.batch:
            return
        images = _batch(images)
        chunks = []
        while len(images):
            n = self.predictor.update_every - self.state.pending
            self.state.reset_batch()
            for _ in range(self.protocol.num_steps):
                super()._cycle(images[:n], texts)
            chunks.append(self.state.batch["incoming"])
            images = images[n:]
        self.state.batch["predictions"] = torch.cat(chunks)


class SoTTAState(State):
    def __init__(self, num_classes, capacity=64, high_threshold=0.99):
        super().__init__()
        if any((type(x) is not int or x < 1 for x in (num_classes, capacity))):
            raise ValueError("Expected positive class count and capacity")
        if not 0 <= high_threshold <= 1:
            raise ValueError("Expected confidence threshold in [0,1]")
        self.num_classes, self.capacity, self.high_threshold = (
            num_classes,
            capacity,
            high_threshold,
        )
        self.memory = {k: [] for k in range(num_classes)}
        self.pending = 0

    def __len__(self):
        return sum(map(len, self.memory.values()))

    @torch.no_grad()
    def update(self, images, preds, confidence):
        if preds.shape != confidence.shape or preds.shape != (len(images),):
            raise ValueError("Expected one pseudo-class and confidence per image")
        if (
            preds.is_floating_point()
            or ((preds < 0) | (preds >= self.num_classes)).any()
            or (not confidence.isfinite().all())
            or ((confidence < 0) | (confidence > 1)).any()
        ):
            raise ValueError("Invalid pseudo-class or confidence")
        for image, label, score in zip(images, preds.tolist(), confidence.tolist()):
            if score < self.high_threshold:
                continue
            if len(self) == self.capacity:
                size = max(map(len, self.memory.values()))
                largest = [k for k, bucket in self.memory.items() if len(bucket) == size]
                victim = label if label in largest else random.choice(largest)
                bucket = self.memory[victim]
                bucket.pop(random.randrange(len(bucket)))
            self.memory[label].append(image.detach().cpu().clone())

    def get_memory(self):
        images = [x for bucket in self.memory.values() for x in bucket]
        return torch.stack(images) if images else None

    def get_extra_state(self):
        return {"memory": self.memory, "pending": self.pending}

    def set_extra_state(self, state):
        self.memory = deepcopy(state["memory"])
        self.pending = state["pending"]


class SoTTAPredictor(Predictor):
    def __init__(self, visual_encoding, textual_encoding, alignment, *, memory_logit_scale=None,
                 update_every=64):
        super().__init__(visual_encoding, textual_encoding, alignment)
        if memory_logit_scale is not None and (
            not math.isfinite(memory_logit_scale) or memory_logit_scale <= 0
        ):
            raise ValueError("Expected positive memory scale")
        if type(update_every) is not int or update_every <= 0:
            raise ValueError("Expected a positive update interval")
        self.memory_logit_scale = memory_logit_scale
        self.update_every = update_every

    @staticmethod
    def _visual(pixels, backbone):
        return _encode(backbone.visual_encoder, pixels, [[None]] * len(pixels), pixels=True)

    @torch.no_grad()
    def _admit(self, images, texts, backbone, state):
        data = state.batch
        backbone.visual_encoder.eval()
        pixels = torch.stack([backbone.preprocess(x) for x in _batch(images)]).detach()
        t = self.textual_encoding(texts, backbone, state=state)
        if t.size(1) != 1 or self.visual_encoding.augmentation is not None:
            raise ValueError("SoTTA requires a single view")
        v = self._visual(pixels, backbone)
        z = self.alignment._logits(v, t, state)[:, 0, :, 0]
        data["incoming"] = z
        data["text"] = t
        raw = torch.cat(
            [
                self.alignment.similarity(self._visual(x, backbone), t, state)
                for x in pixels.split(1)
            ]
        )[:, 0, :, 0]
        state.pending = (state.pending + len(pixels)) % self.update_every
        scale = self.memory_logit_scale
        if scale is None:
            scale = 1 / self.alignment.temperature
        scores = (raw * scale).softmax(1).max(1).values
        labels = raw.argmax(1)
        state.update(pixels, labels, scores)
        data["empty"] = (v[:0], t, z[:0, None, :, None])
        memory = state.get_memory()
        if memory is None or state.pending:
            data["replay"] = None
        else:
            loader = DataLoader(TensorDataset(memory), batch_size=len(memory), shuffle=True)
            data["replay"] = next(iter(loader))[0]

    def forward(self, images, texts, backbone, state=None, stage=None):
        if state is None or len(texts) != state.num_classes:
            raise ValueError("Memory and vocabulary sizes must agree")
        data = state.batch
        if "replay" not in data:
            self._admit(images, texts, backbone, state)
        if data["replay"] is None:
            return data["empty"]
        backbone.visual_encoder.train()
        v = self._visual(data["replay"], backbone)
        t = data["text"]
        z = self.alignment._logits(v, t, state)[:, 0, :, 0]
        data["replay_logits"] = z
        return (v, t, z.softmax(1)[:, None, :, None])


class _Entropy(Objective):
    def forward(self, vis_feat, text_feat, probs, state=None):
        p = probs[:, 0, :, 0]
        return (-p * (p + 1e-06).log()).sum(1).mean()


class _SoTTATarget(Target):
    def __call__(self, backbone, predictor, state=None):
        super().__call__(backbone, predictor, state)
        for name, layer in backbone.visual_encoder.named_modules():
            if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
                layer.momentum = 0.2
            if name == "norm" or any(
                (x in name for x in ("layer4", "blocks.9", "blocks.10", "blocks.11", "norm."))
            ):
                layer.requires_grad_(False)
