# Robust Test-Time Adaptation in Dynamic Scenarios
# https://arxiv.org/abs/2303.13899
from copy import deepcopy
from dataclasses import dataclass
import math

import torch
from torch import nn

from snaptta import Adapter, Predictor, Protocol, State, TTAPipeline
from snaptta.adapter import Objective, Target
from ..predictor.visual_encoding import _batch, _encode
from .source import _source_inference
from .tent import _LastForward


class RoTTA(TTAPipeline):
    def __init__(self, backbone, num_classes=10, *, capacity=64, update_frequency=64, lambda_t=1.0,
                 lambda_u=1.0, nu=0.001, alpha=0.05, transform=None, lr=0.001,
                 num_steps=1, mode='online', template=None):
        if num_steps < 1:
            raise ValueError("Expected at least one step")
        if type(update_frequency) is not int or update_frequency < 1:
            raise ValueError("Expected positive update frequency")
        base = _source_inference(backbone, template=template, temperature=None)
        visual = backbone.visual_encoder
        robust = False
        for parent in list(visual.modules()):
            for name, layer in list(parent.named_children()):
                if isinstance(layer, (nn.BatchNorm1d, nn.BatchNorm2d)):
                    setattr(parent, name, _RobustBN(layer, alpha))
                    robust = True
        normalization = None
        for op in getattr(backbone.preprocess, "transforms", ()):
            if hasattr(op, "mean") and hasattr(op, "std"):
                normalization = (op.mean, op.std)
        components = (base.visual_encoding, base.textual_encoding, base.alignment)
        predictor = RoTTAPredictor(
            *components,
            frequency=update_frequency,
            transform=transform,
            normalization=normalization,
        )
        target = _Target() if robust else _Target("visual_encoder", ["layer_norm", "batch_norm"])
        adapter = Adapter(
            RoTTAObjective(), target, torch.optim.Adam, dict(lr=lr, eps=1e-08)
        )
        inference = _LastForward(*components, key="incoming")
        state = RoTTAState(visual, num_classes, capacity, lambda_t, lambda_u, nu)
        super().__init__(backbone, predictor, adapter, inference, Protocol(num_steps, mode), state)

    def _cycle(self, images, texts):
        self.state.reset_batch()
        while True:
            super()._cycle(images, texts)
            data = self.state.batch
            if data["due"]:
                self.state.update_teacher(self.backbone.visual_encoder)
            if data["cursor"] == len(data["pixels"]):
                break


@dataclass
class _Item:
    image: torch.Tensor
    uncertainty: float
    age: int = 0


class _CSTU:
    def __init__(self, num_classes, capacity=64, lambda_t=1.0, lambda_u=1.0):
        if type(num_classes) is not int or num_classes < 2:
            raise ValueError("Expected at least two classes")
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Expected positive capacity")
        if not all((math.isfinite(x) and x >= 0 for x in (lambda_t, lambda_u))):
            raise ValueError("Expected finite nonnegative score weights")
        self.capacity = capacity
        self.lambda_t, self.lambda_u = (lambda_t, lambda_u)
        self.buckets = [[] for _ in range(num_classes)]

    def score(self, age, uncertainty):
        return self.lambda_t / (
            1 + math.exp(-age / self.capacity)
        ) + self.lambda_u * uncertainty / math.log(len(self.buckets))

    def items(self):
        for bucket in self.buckets:
            yield from bucket

    def add_instance(self, image, pred, uncertainty):
        if type(pred) is not int or not 0 <= pred < len(self.buckets):
            raise ValueError("Invalid pseudo-class")
        if not math.isfinite(uncertainty):
            raise ValueError("Expected finite uncertainty")
        dest = self.buckets[pred]
        candidates = []
        if len(dest) >= self.capacity / len(self.buckets):
            candidates = [dest]
        elif sum(map(len, self.buckets)) == self.capacity:
            largest = max(map(len, self.buckets))
            candidates = [b for b in self.buckets if len(b) == largest]
        worst = -math.inf
        victim = None
        for bucket in candidates:
            for index, item in enumerate(bucket):
                value = self.score(item.age, item.uncertainty)
                if value >= worst:
                    worst, victim = (value, (bucket, index))
        if victim is None or worst > self.score(0, uncertainty):
            entry = _Item(image.detach().to("cpu", copy=True), uncertainty)
            if victim is not None:
                victim[0].pop(victim[1])
            dest.append(entry)
        for item in self.items():
            item.age += 1

    def get_memory(self):
        entries = list(self.items())
        return ([e.image for e in entries], [e.age / self.capacity for e in entries])


class _RobustBN(nn.Module):
    def __init__(self, layer, alpha=0.05):
        super().__init__()
        if not 0 <= alpha <= 1 or not layer.track_running_stats or (not layer.affine):
            raise ValueError("Expected alpha in [0,1] and affine BN with running statistics")
        self.alpha, self.eps = (alpha, layer.eps)
        self.weight, self.bias = (layer.weight, layer.bias)
        self.register_buffer("source_mean", layer.running_mean.detach().clone())
        self.register_buffer("source_var", layer.running_var.detach().clone())

    def forward(self, x):
        mean, var = (self.source_mean, self.source_var)
        if self.training:
            axes = (0, *range(2, x.ndim))
            batch_var, batch_mean = torch.var_mean(x, dim=axes, unbiased=False)
            mean = (1 - self.alpha) * mean + self.alpha * batch_mean
            var = (1 - self.alpha) * var + self.alpha * batch_var
            self.source_mean.copy_(mean.detach())
            self.source_var.copy_(var.detach())
        shape = (1, -1) + (1,) * (x.ndim - 2)
        normalized = (x - mean.view(shape)) / torch.sqrt(var.view(shape) + self.eps)
        return normalized * self.weight.view(shape) + self.bias.view(shape)


class RoTTAState(State):
    mutable_modules = ("teacher",)

    def __init__(self, student, num_classes, capacity=64, lambda_t=1.0, lambda_u=1.0, nu=0.001):
        super().__init__()
        if not 0 <= nu <= 1:
            raise ValueError("Expected teacher update fraction in [0,1]")
        self.memory = _CSTU(num_classes, capacity, lambda_t, lambda_u)
        self.current_instance = 0
        self.nu = nu
        self.teacher = deepcopy(student).requires_grad_(False)

    @torch.no_grad()
    def update_teacher(self, student):
        src = dict(student.named_parameters())
        dst = dict(self.teacher.named_parameters())
        if src.keys() != dst.keys() or any(
            (
                (p.shape, p.device, p.dtype) != (dst[k].shape, dst[k].device, dst[k].dtype)
                for k, p in src.items()
            )
        ):
            raise ValueError("Student and teacher parameters must match")
        for name, param in src.items():
            teacher = dst[name]
            teacher.copy_((1 - self.nu) * teacher + self.nu * param)

    def get_extra_state(self):
        return (self.memory.buckets, self.current_instance)

    def set_extra_state(self, state):
        self.memory.buckets, self.current_instance = deepcopy(state)


def _strong(x, normalization):
    from torchvision import transforms as T
    from torchvision.transforms import functional as F

    if normalization is not None:
        mean, std = [x.new_tensor(v).view(1, -1, 1, 1) for v in normalization]
        x = x * std + mean
    x = x.clamp(0, 1)
    ops = [
        (F.adjust_brightness, 0.6, 1.4),
        (F.adjust_contrast, 0.7, 1.3),
        (F.adjust_saturation, 0.5, 1.5),
        (F.adjust_hue, -0.06, 0.06),
        (F.adjust_gamma, 0.7, 1.3),
    ]
    for index in torch.randperm(5).tolist():
        fn, lo, hi = ops[index]
        x = fn(x.clamp(1e-08, 1.0) if index == 4 else x, torch.empty(()).uniform_(lo, hi).item())
    size = x.shape[-1]
    x = T.Compose(
        [
            T.Pad(size // 2, padding_mode="edge"),
            T.RandomAffine(
                15,
                translate=(1 / 16, 1 / 16),
                scale=(0.9, 1.1),
                interpolation=T.InterpolationMode.BILINEAR,
            ),
            T.GaussianBlur(5, (0.001, 0.5)),
            T.CenterCrop(size),
            T.RandomHorizontalFlip(),
        ]
    )(x)
    x = (x + (torch.randn(x.shape) * 0.005).to(x.device)).clamp(0, 1)
    return x if normalization is None else (x - mean) / std


class RoTTAPredictor(Predictor):
    def __init__(self, *args, frequency, transform, normalization):
        super().__init__(*args)
        self.frequency = frequency
        self.transform = transform
        self.normalization = normalization

    def _scores(self, pixels, tower, t, state):
        v = _encode(tower, pixels, [[None]] * len(pixels), pixels=True)
        return (v, self.alignment._logits(v, t, state)[:, 0, :, 0])

    @torch.no_grad()
    def _admit(self, images, texts, backbone, state):
        if len(texts) != len(state.memory.buckets):
            raise ValueError("Vocabulary and memory class counts differ")
        state.teacher.eval()
        backbone.visual_encoder.eval()
        pixels = torch.stack([backbone.preprocess(x) for x in _batch(images)]).detach()
        t = self.textual_encoding(texts, backbone, state=state)
        v, z = self._scores(pixels, state.teacher, t, state)
        p = z.softmax(1)
        entropy = (-p * (p + 1e-06).log()).sum(1)
        state.batch.update(
            incoming=z,
            text=t,
            empty=(v[:0], t, z[:0, None, :, None]),
            pixels=pixels,
            labels=p.argmax(1).tolist(),
            entropy=entropy.tolist(),
            cursor=0,
        )

    def forward(self, images, texts, backbone, state=None, stage=None):
        data = state.batch
        if "cursor" not in data:
            self._admit(images, texts, backbone, state)
        stop = len(data["pixels"])
        stop = min(stop, data["cursor"] + self.frequency - state.current_instance % self.frequency)
        for i in range(data["cursor"], stop):
            state.memory.add_instance(data["pixels"][i], data["labels"][i], data["entropy"][i])
            state.current_instance += 1
        data["cursor"] = stop
        data["due"] = state.current_instance % self.frequency == 0
        if not data["due"]:
            return data["empty"]
        images, ages = state.memory.get_memory()
        if not images:
            return data["empty"]
        student = backbone.visual_encoder.train()
        state.teacher.train()
        pixels = torch.stack(images).to(next(student.parameters()).device)
        if self.transform is None:
            strong = _strong(pixels, self.normalization)
        else:
            strong = self.transform(pixels.clone())
        t = data["text"]
        with torch.no_grad():
            _, data["teacher_logits"] = self._scores(pixels, state.teacher, t, state)
        v, z = self._scores(strong, student, t, state)
        data["student_logits"] = z
        data["ages"] = torch.tensor(ages, dtype=torch.float32, device=z.device)
        return (v, t, z.softmax(1)[:, None, :, None])


class RoTTAObjective(Objective):
    target_type = "probs"

    def forward(self, vis_feat, text_feat, probs, state=None):
        data = state.batch
        z, teacher = (data["student_logits"], data["teacher_logits"].detach())
        decay = torch.exp(-data["ages"])
        loss = -(teacher.softmax(1) * z.log_softmax(1)).sum(1)
        return (loss * (decay / (1 + decay))).mean()


class _Target(Target):
    def __call__(self, backbone, predictor, state=None):
        super().__call__(backbone, predictor, state)
        for layer in backbone.visual_encoder.modules():
            if isinstance(layer, _RobustBN):
                layer.requires_grad_(True)
