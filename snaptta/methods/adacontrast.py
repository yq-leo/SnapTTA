# Contrastive Test-Time Adaptation
# https://arxiv.org/abs/2204.10377
from copy import deepcopy
import math
import random

import torch
from torch.nn import functional as F

from snaptta import Adapter, Predictor, Protocol, State, TTAPipeline
from snaptta.adapter import Objective, Target
from ..predictor.visual_encoding import _batch, _encode
from .source import _source_inference


class AdaContrast(TTAPipeline):
    def __init__(self, backbone, num_classes=10, *, embedding_dim=None, queue_size=16384,
                 momentum=0.999, n_neighbors=None, transforms=None, lr=None, num_steps=1,
                 mode='online', template=None, total_steps=15 * 79, temperature=0.07, beta_tta=1.0,
                 beta_ins=None, beta_reg=None):
        if embedding_dim is None:
            embedding_dim = backbone.visual_encoder.output_dim
        if total_steps < 1 or num_steps < 1:
            raise ValueError("Expected positive adaptation and schedule lengths")
        base = _source_inference(backbone, template=template, temperature=None)
        state = AdaContrastState(
            backbone.visual_encoder, num_classes, embedding_dim, queue_size, momentum
        )
        state.register_buffer("progress", torch.zeros_like(state.queue_ptr))
        if n_neighbors is None:
            n_neighbors = 10
        predictor = AdaContrastPredictor(
            base.visual_encoding,
            base.textual_encoding,
            base.alignment,
            transforms=_transforms() if transforms is None else transforms,
            n_neighbors=n_neighbors,
        )
        objective = AdaContrastObjective(
            beta_tta=beta_tta, beta_ins=beta_ins, beta_reg=beta_reg, temperature=temperature
        )
        if lr is None:
            lr = 0.0002
        optimizer, kwargs = (
            torch.optim.SGD,
            dict(lr=lr, weight_decay=0.0001, momentum=0.9, nesterov=True),
        )
        target = _Target("visual_encoder", "full")
        adapter = Adapter(objective, target, optimizer, kwargs, update=True)
        super().__init__(backbone, predictor, adapter, base, Protocol(num_steps, mode), state)
        self.base_lr, self.total_steps = (lr, total_steps)

    @torch.no_grad()
    def initialize_bank(self, batches, texts):
        state = self.state
        if self._vocabulary is not None or hasattr(state, "bank_features"):
            raise ValueError("Initialize the original target bank once before adaptation")
        texts = tuple(texts)
        if len(texts) != state.num_classes:
            raise ValueError("Inconsistent vocabulary size")
        t = self.predictor.textual_encoding(texts, self.backbone, state=state)
        rows = [self.predictor.bank(batch, t, self.backbone, state) for batch in batches]
        if not rows:
            raise ValueError("Empty target bank")
        features, probs = map(torch.cat, zip(*rows))
        order = torch.randperm(len(features)).to(features.device)
        state.register_buffer("bank_features", features[order])
        state.register_buffer("bank_probs", probs[order])
        state.register_buffer("bank_ptr", torch.zeros_like(state.queue_ptr))
        self._bank_texts = texts

    def forward(self, images, texts):
        texts = (texts,) if isinstance(texts, str) else tuple(texts)
        if not hasattr(self.state, "bank_features"):
            self.initialize_bank([images], texts)
        if texts != self._bank_texts:
            raise ValueError("Vocabulary differs from target bank")
        return super().forward(images, texts)

    def _cycle(self, images, texts):
        state = self.state
        opt = self.adapter.optimizer
        for group in opt.param_groups:
            group["lr"] = (
                self.base_lr
                * 0.5
                * (1 + math.cos(math.pi * state.progress.item() / self.total_steps))
            )
        super()._cycle(images, texts)
        with torch.no_grad():
            w = self.predictor._features(state.batch["weak"], state.key_encoder)
            p = self.predictor._scores(w, state.batch["text"], state).softmax(1)
            n = len(state.bank_features)
            skip = max(0, len(w) - n)
            slots = (state.bank_ptr + torch.arange(skip, len(w), device=w.device)) % n
            state.bank_features[slots] = w[skip:]
            state.bank_probs[slots] = p[skip:]
            state.bank_ptr.add_(len(w)).remainder_(n)
            state.progress.add_(1)


class AdaContrastState(State):
    def __init__(self, student, num_classes, embedding_dim, queue_size=16384, momentum=0.999):
        super().__init__()
        if any((type(n) is not int or n < 1 for n in (num_classes, embedding_dim, queue_size))):
            raise ValueError("Expected positive class, embedding and queue dimensions")
        if not 0 <= momentum <= 1:
            raise ValueError("Invalid AdaContrast momentum")
        self.key_encoder = deepcopy(student).requires_grad_(False)
        self.mutable_modules = ("key_encoder",)
        self.num_classes = num_classes
        self.queue_size = queue_size
        self.momentum = momentum
        device = next(student.parameters()).device
        features = torch.randn(embedding_dim, queue_size, device="cpu")
        labels = torch.randint(num_classes, (queue_size,), device="cpu")
        features = F.normalize(features, dim=0)
        self.register_buffer("mem_feat", features.to(device))
        self.register_buffer("mem_labels", labels.to(device))
        self.register_buffer("queue_ptr", torch.zeros((), device=device, dtype=torch.long))

    @torch.no_grad()
    def update_memory(self, keys, pseudo_labels):
        if keys.shape != (len(keys), self.mem_feat.size(0)) or not keys.is_floating_point():
            raise ValueError("Expected floating key matrix with matching embedding width")
        if pseudo_labels.shape != (len(keys),) or pseudo_labels.dtype != torch.long:
            raise ValueError("Expected a class index per key")
        if keys.device != self.mem_feat.device or pseudo_labels.device != keys.device:
            raise ValueError("Queue and incoming tensors must share a device")
        if (
            not torch.isfinite(keys).all()
            or ((pseudo_labels < 0) | (pseudo_labels >= self.num_classes)).any()
        ):
            raise ValueError("Invalid features or pseudo-labels")
        skip = max(0, len(keys) - self.queue_size)
        slots = (
            self.queue_ptr + torch.arange(skip, len(keys), device=keys.device)
        ) % self.queue_size
        self.mem_feat[:, slots] = keys[skip:].T.to(self.mem_feat)
        self.mem_labels[slots] = pseudo_labels[skip:]
        self.queue_ptr.add_(len(keys)).remainder_(self.queue_size)

    @torch.no_grad()
    def update_key_encoder(self, student):
        source = dict(student.named_parameters())
        target = dict(self.key_encoder.named_parameters())
        if source.keys() != target.keys() or any(
            (
                (p.shape, p.device, p.dtype) != (target[k].shape, target[k].device, target[k].dtype)
                for k, p in source.items()
            )
        ):
            raise ValueError("Incompatible key and query parameters")
        for name, p in target.items():
            p.copy_(p * self.momentum + source[name] * (1 - self.momentum))


@torch.no_grad()
def _neighbors(weak, features, probs, count, *, cosine):
    if count < 1 or not len(features) or len(features) != len(probs):
        raise ValueError("Expected positive neighbor count and nonempty aligned bank")
    if not len(weak):
        return (probs.new_empty((0,), dtype=torch.long), probs[:0])
    averages = []
    for chunk in weak.split(64):
        if cosine:
            distances = 1 - F.normalize(chunk, dim=1) @ F.normalize(features, dim=1).T
        else:
            distances = torch.cdist(chunk.float(), features.float())
        indices = distances.sort().indices[:, :count]
        averages.append(probs[indices].mean(1))
    refined = torch.cat(averages)
    return (refined.argmax(1), refined)


class AdaContrastObjective(Objective):
    def __init__(self, *, beta_tta=1.0, beta_ins=None, beta_reg=None, temperature=0.07):
        super().__init__()
        if not 0 < temperature < float("inf"):
            raise ValueError("Invalid contrastive temperature")
        default = 1.0
        self.beta_tta = beta_tta
        self.beta_ins = default if beta_ins is None else beta_ins
        self.beta_reg = default if beta_reg is None else beta_reg
        self.temperature = temperature

    def instance_loss(self, queries, keys, pseudo_labels, negative_features, negative_labels):
        positive = torch.einsum("nc,nc->n", queries, keys.detach()).unsqueeze(1)
        negatives = negative_features.detach()
        scores = torch.einsum("nc,ck->nk", queries, negatives)
        logits = torch.cat((positive, scores), 1) / self.temperature
        mask = torch.ones_like(logits, dtype=torch.bool)
        mask[:, 1:] = pseudo_labels[:, None] != negative_labels
        logits = torch.where(mask, logits, logits.new_tensor([float("-inf")]))
        return F.cross_entropy(logits, torch.zeros_like(pseudo_labels))

    @staticmethod
    def _div(probs):
        marginal = probs.mean(0)
        return -torch.sum(-marginal * torch.log(marginal + 1e-08))

    def forward(self, vis_feat, text_feat, probs, state=None):
        data = state.batch
        labels = data["pseudo_labels"]
        instance = self.instance_loss(
            vis_feat[:, 0], data["keys"], labels, data["negative_features"], data["negative_labels"]
        )
        classification = F.cross_entropy(data["query_logits"], labels)
        diversity = self._div(probs[:, 0, :, 0])
        return self.beta_tta * classification + self.beta_ins * instance + self.beta_reg * diversity


def _blur(x):
    from PIL import ImageFilter
    from torchvision.transforms import functional as TF

    kernel = ImageFilter.GaussianBlur(random.uniform(0.1, 2.0))
    if not torch.is_tensor(x):
        return x.filter(kernel)
    return torch.stack([TF.to_tensor(TF.to_pil_image(im).filter(kernel)) for im in x]).to(x.device)


def _transforms():
    from torchvision import transforms as T

    finish = [T.RandomHorizontalFlip()]
    finish.append(T.ToTensor())
    finish.append(T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]))
    options = {}
    weak = T.Compose([T.Resize((256, 256), **options), T.RandomCrop(224), *finish])
    strong = T.Compose(
        [
            T.RandomResizedCrop(224, scale=(0.2, 1.0), **options),
            T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
            T.RandomGrayscale(0.2),
            T.RandomApply([_blur], p=0.5),
            *finish,
        ]
    )
    return (weak, strong, strong)


class AdaContrastPredictor(Predictor):
    def __init__(self, *args, transforms, n_neighbors):
        super().__init__(*args)
        if len(transforms) != 3 or type(n_neighbors) is not int or n_neighbors < 1:
            raise ValueError("Expected three view transforms and positive neighbor count")
        self.transforms = transforms
        self.n_neighbors = n_neighbors

    def _features(self, pixels, tower):
        return _encode(tower, pixels, [[None]] * len(pixels), pixels=True)[:, 0]

    def _scores(self, features, text, state):
        scores = F.normalize(features, dim=1) @ F.normalize(text[:, 0], dim=1).T
        return scores * (1 / self.alignment.temperature)
        return self.alignment._logits(features[:, None], text, state)[:, 0, :, 0]

    @torch.no_grad()
    def bank(self, images, text, backbone, state):
        features = self.visual_encoding(images, backbone, state=state)[:, 0]
        probs = self._scores(features, text, state).softmax(1)
        return (features, probs)

    def forward(self, images, texts, backbone, state=None, stage=None):
        images = _batch(images)
        if len(texts) != state.num_classes:
            raise ValueError("Inconsistent vocabulary size")
        text = self.textual_encoding(texts, backbone, state=state)
        student = backbone.visual_encoder
        bank = (state.bank_features, state.bank_probs)
        views = [[transform(image) for transform in self.transforms] for image in images]
        weak, query, key = map(torch.stack, zip(*views))
        with torch.no_grad():
            w = self._features(weak, student)
            labels, refined = _neighbors(w, *bank, self.n_neighbors, cosine=True)
        raw = self._features(query, student)
        logits = self._scores(raw, text, state)
        q = F.normalize(raw, dim=1)
        with torch.no_grad():
            state.update_key_encoder(student)
            shuffle = torch.randperm(len(key)).to(key.device)
            key = key[shuffle]
            keys = F.normalize(self._features(key, state.key_encoder), dim=1)
            keys = keys[shuffle.argsort().to(keys.device)]
            snapshot = state.mem_feat.clone()
            state.update_memory(keys, labels)
            negatives = state.mem_labels.clone()
        state.batch.update(
            pseudo_labels=labels,
            refined_probs=refined,
            keys=keys,
            query_logits=logits,
            negative_features=snapshot,
            negative_labels=negatives,
            weak=weak,
            text=text,
        )
        return (q[:, None], F.normalize(text, dim=-1), logits.softmax(1)[:, None, :, None])


class _Target(Target):
    def __call__(self, backbone, predictor, state=None):
        super().__call__(backbone, predictor, state)
        backbone.visual_encoder.train()
        state.key_encoder.train()
