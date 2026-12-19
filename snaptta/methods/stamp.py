# STAMP: Outlier-Aware Test-Time Adaptation with Stable Memory Replay
# https://arxiv.org/abs/2407.15773
from copy import deepcopy
import math
import random

import torch
from torch import nn

from snaptta import Adapter, Predictor, Protocol, State, TTAPipeline
from snaptta.adapter import Objective, SAM, Target, sam_first_update, sam_second_update
from snaptta.predictor import Augmentation
from ..predictor.visual_encoding import _batch, _encode
from .source import _source_inference
from .tent import _LastForward


class STAMP(TTAPipeline):
    def __init__(self, backbone, num_classes=10, *, capacity=None, alpha=None,
                 use_consistency_filtering=None, use_sam=None, num_steps=1, mode='online', lr=None,
                 temperature=None, template=None, num_augment=None, transform=None):
        objective = STAMPObjective()
        if num_steps < 1:
            raise ValueError("Expected at least one step")
        if capacity is None:
            capacity = 64
        if alpha is None:
            alpha = 0.25
        if use_sam is None:
            use_sam = True
        if use_consistency_filtering is None:
            use_consistency_filtering = True
        if num_augment is None:
            num_augment = 15
        if lr is None:
            lr = 0.1
        if type(num_augment) is not int or num_augment < 0:
            raise ValueError("Expected nonnegative augmentation count")
        augmentation = None
        if num_augment:
            augmentation = Augmentation(
                transform if transform is not None else _CifarView(),
                num_views=num_augment,
                include_original=True,
            )
        base = _source_inference(
            backbone, template=template, temperature=temperature
        )
        encoders = (base.visual_encoding, base.textual_encoding, base.alignment)
        frozen = (
            deepcopy(backbone.visual_encoder).requires_grad_(False)
            if use_consistency_filtering
            else None
        )
        predictor = STAMPPredictor(encoders, frozen, augmentation, alpha)
        target = _Target("visual_encoder", ["batch_norm", "layer_norm"])
        kwargs = dict(lr=lr)
        optimizer = torch.optim.SGD
        if use_sam:
            kwargs.update(base_optimizer=optimizer, rho=0.05)
            optimizer = _ScheduledSAM
        adapter = Adapter(
            objective,
            target,
            optimizer,
            kwargs,
            update=[sam_first_update, sam_second_update] if use_sam else True,
        )
        inference = _LastForward(*encoders, key="marginal")
        super().__init__(
            backbone,
            predictor,
            adapter,
            inference,
            Protocol(num_steps, mode),
            STAMPState(num_classes, capacity),
        )


class STAMPState(State):
    def __init__(self, num_classes, capacity=64, momentum=0.9):
        super().__init__()
        if (
            any((type(x) is not int or x <= 0 for x in (num_classes, capacity)))
            or not 0 <= momentum < 1
        ):
            raise ValueError("Invalid STAMP memory settings")
        self.num_classes, self.capacity, self.momentum = (num_classes, capacity, momentum)
        self.memory = {c: [] for c in range(num_classes)}
        self.register_buffer("count_class", torch.zeros(num_classes))

    def __len__(self):
        return sum(map(len, self.memory.values()))

    @torch.no_grad()
    def update(self, images, preds):
        if (
            preds.shape != (len(images),)
            or preds.is_floating_point()
            or ((preds < 0) | (preds >= self.num_classes)).any()
        ):
            raise ValueError("Expected one valid class per image")
        scores = self.count_class.tolist()
        for image, label in zip(images, preds.tolist()):
            if len(self) >= self.capacity:
                occupied = [c for c, bucket in self.memory.items() if bucket]
                largest = max((scores[c] for c in occupied))
                victim = random.choice([c for c in occupied if scores[c] == largest])
                self.memory[victim].pop(0)
            self.memory[label].append(image.detach().cpu().clone())

    @torch.no_grad()
    def get_memory(self):
        images = [item for bucket in self.memory.values() for item in bucket]
        if not images:
            return None
        delta = self.count_class.new_tensor(
            [(1 - self.momentum) * len(b) for b in self.memory.values()]
        )
        self.count_class.copy_(self.momentum * self.count_class + delta)
        return torch.stack(images)

    def get_extra_state(self):
        return {"memory": self.memory}

    def set_extra_state(self, state):
        self.memory = deepcopy(state["memory"])


class _CifarView:
    def __init__(self):
        from torchvision import transforms as T

        self.geometry = T.Compose(
            [
                T.Pad(16, padding_mode="edge"),
                T.RandomAffine(
                    15,
                    translate=(1 / 16, 1 / 16),
                    scale=(0.9, 1.1),
                    interpolation=T.InterpolationMode.BILINEAR,
                ),
                T.GaussianBlur(5, sigma=(0.001, 0.5)),
                T.CenterCrop(32),
                T.RandomHorizontalFlip(),
            ]
        )

    def __call__(self, image):
        from torchvision.transforms import functional as TF

        tensor = torch.is_tensor(image)
        x = TF.convert_image_dtype(image, torch.float32) if tensor else TF.to_tensor(image)
        x = x.clamp(0, 1)
        ops = [
            (TF.adjust_brightness, 0.6, 1.4),
            (TF.adjust_contrast, 0.7, 1.3),
            (TF.adjust_saturation, 0.5, 1.5),
            (TF.adjust_hue, -0.06, 0.06),
            (TF.adjust_gamma, 0.7, 1.3),
        ]
        for i in torch.randperm(5).tolist():
            fn, low, high = ops[i]
            factor = torch.empty(()).uniform_(low, high).item()
            x = fn(x.clamp_min(1e-08) if i == 4 else x, factor)
        x = self.geometry(x)
        x = (x + torch.randn(x.size()).to(x) * 0.005).clamp(0, 1)
        return x if tensor else TF.to_pil_image(x)


class STAMPPredictor(Predictor):
    def __init__(self, encoders, model0, augmentation, alpha):
        super().__init__(*encoders)
        if not math.isfinite(alpha) or alpha < 0:
            raise ValueError("Expected finite nonnegative entropy threshold")
        self.model0 = model0
        self.augmentation = augmentation
        self.alpha = alpha

    def _encode_view(self, pixels, tower, t, state):
        v = _encode(tower, pixels, [[None]] * len(pixels), pixels=True)
        logits = self.alignment._logits(v, t, state)[:, 0, :, 0]
        return (v, logits)

    @torch.no_grad()
    def _admit(self, images, texts, backbone, state):
        data = state.batch
        if "views" not in data:
            groups = (
                self.augmentation(images, state=state)
                if self.augmentation is not None
                else [[x] for x in _batch(images)]
            )
            if not groups or not groups[0] or any((len(g) != len(groups[0]) for g in groups)):
                raise ValueError("Expected rectangular original-first views")
            data["views"] = [
                torch.stack([backbone.preprocess(x) for x in view]) for view in zip(*groups)
            ]
        pixels, *augmented = data["views"]
        t = self.textual_encoding(texts, backbone, state=state)
        if t.size(1) != 1 or len(t) != state.num_classes:
            raise ValueError("Expected one prototype per memory class")
        tower = backbone.visual_encoder.train()
        v, z = self._encode_view(pixels, tower, t, state)
        consistent = torch.ones(len(z), dtype=torch.bool, device=z.device)
        if self.model0 is not None:
            _, frozen = self._encode_view(pixels, self.model0.train(), t, state)
            consistent = z.argmax(1) == frozen.argmax(1)
        probs = [z.softmax(1)]
        for view in augmented:
            _, logits = self._encode_view(view, tower, t, state)
            probs.append(logits.softmax(1))
        marginal = torch.stack(probs).mean(0)
        entropy = -(marginal * (marginal + 1e-05).log()).sum(1)
        mask = consistent & (entropy < self.alpha * math.log(len(t)))
        labels = z.argmax(1)
        state.update(pixels[mask.to(pixels.device)], labels[mask])
        data.update(
            marginal=marginal,
            consistent=consistent,
            mask=mask,
            labels=labels,
            memory_images=state.get_memory(),
            text=t,
            empty=(v[:0], t, marginal[:0, None, :, None]),
        )

    def forward(self, images, texts, backbone, state=None, stage=None):
        if stage is None or stage == (0,):
            self._admit(images, texts, backbone, state)
        data = state.batch
        if data["memory_images"] is None:
            return data["empty"]
        t = data["text"]
        v, logits = self._encode_view(data["memory_images"], backbone.visual_encoder, t, state)
        data["replay_logits"] = logits
        return (v, t, logits.softmax(1)[:, None, :, None])


def _entropy(logits: torch.Tensor) -> torch.Tensor:
    x = logits / 1
    return -(x.softmax(1) * x.log_softmax(1)).sum(1)


class STAMPObjective(Objective):
    def forward(self, vis_feat, text_feat, probs, state=None):
        if vis_feat.size(1) != 1 or text_feat.size(1) != 1:
            raise ValueError("Expected single-view replay")
        h = _entropy(state.batch["replay_logits"])
        inv = 1 / torch.exp(h)
        weights = inv / inv.sum() * state.capacity
        return (weights * h).mean()


class _ScheduledSAM(SAM):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(self.base_optimizer, 150)

    def second_step(self, zero_grad=False):
        super().second_step(zero_grad)
        self.scheduler.step()

    def state_dict(self):
        return dict(super().state_dict(), scheduler=self.scheduler.state_dict())

    def load_state_dict(self, state_dict):
        values = state_dict.copy()
        scheduler = values.pop("scheduler")
        super().load_state_dict(values)
        self.scheduler.load_state_dict(scheduler)


class _Target(Target):
    def __call__(self, backbone, predictor, state=None):
        super().__call__(backbone, predictor, state)
        for tower in (backbone.visual_encoder, predictor.model0):
            if tower is None:
                continue
            for name, layer in tower.named_modules():
                if isinstance(layer, nn.BatchNorm2d):
                    layer.track_running_stats = False
                    layer.running_mean = layer.running_var = None
                if name == "norm" or any(
                    (
                        x in name
                        for x in (
                            "layer4",
                            "conv5_x",
                            "blocks.9",
                            "blocks.10",
                            "blocks.11",
                            "norm.",
                        )
                    )
                ):
                    layer.requires_grad_(False)
