# Efficient Test-Time Adaptation of Vision-Language Models
# https://arxiv.org/abs/2403.18293
from copy import deepcopy
import math

import torch
import torch.nn.functional as F

from snaptta import Adapter, Inference, Predictor, Protocol, State, TTAPipeline
from snaptta.predictor import Alignment, Prompting, TextualEncoding, VisualEncoding


class TDA(TTAPipeline):
    def __init__(self, backbone, *, mode='online', template=None, pos_capacity=3, neg_capacity=2,
                 entropy_threshold=(0.2, 0.5), pos_alpha_beta=(2.0, 5.0),
                 neg_alpha_beta=(0.117, 1.0), mask_threshold=(0.03, 1.0)):
        if template is None:
            template = "a photo of a {}."
        if not isinstance(template, str):
            raise ValueError("Expected one prompt template")
        state = TDAState(pos_capacity, neg_capacity, entropy_threshold)
        visual = VisualEncoding()
        textual = TextualEncoding(Prompting(template))
        predictor = Predictor(visual, textual, _BaseAlignment())
        alignment = TDAAlignment(pos_alpha_beta, neg_alpha_beta, mask_threshold)
        inference = _OfficialInference(visual, textual, alignment)
        super().__init__(
            backbone.eval().requires_grad_(False),
            predictor,
            TDAAdapter(),
            inference,
            Protocol(mode=mode),
            state,
        )


def _interval(pair):
    low, high = pair
    if not 0 <= low < high <= 1:
        raise ValueError("Expected ordered thresholds in [0, 1]")
    return (low, high)


class TDAState(State):
    def __init__(self, pos_capacity=3, neg_capacity=2, entropy_threshold=(0.2, 0.5)):
        super().__init__()
        if any((type(n) is not int or n < 1 for n in (pos_capacity, neg_capacity))):
            raise ValueError("Positive integer cache capacities required")
        self.pos_capacity, self.neg_capacity = (pos_capacity, neg_capacity)
        self.entropy_threshold = _interval(entropy_threshold)
        self.pos_cache, self.neg_cache = ({}, {})
        self._classes = None

    def get_extra_state(self):
        return (self.pos_cache, self.neg_cache, self._classes)

    def set_extra_state(self, state):
        self.pos_cache, self.neg_cache, self._classes = deepcopy(state)

    @staticmethod
    def _insert(cache, label, item, capacity):
        bucket = cache.setdefault(label, [])
        bucket.append(item)
        bucket.sort(key=lambda entry: entry[1])
        del bucket[capacity:]

    @torch.no_grad()
    def update(self, features, probs, *, logits=None):
        if features.ndim != 2 or probs.ndim != 2 or len(features) != 1 or (len(probs) != 1):
            raise ValueError("TDA requires one sample at a time")
        classes = probs.size(1)
        if classes < 2 or self._classes not in (None, classes) or features.device != probs.device:
            raise ValueError("Inconsistent TDA classes or device")
        v = features[0]
        if self.pos_cache:
            key = next(iter(self.pos_cache.values()))[0][0]
            if (key.shape, key.device, key.dtype) != (v.shape, v.device, v.dtype):
                raise ValueError("TDA feature space changed")
        if logits is None:
            p = probs.float()
            loss = -torch.special.xlogy(p, p).sum(1)
            label = probs.argmax(1).item()
        else:
            x = logits
            loss = -(x.softmax(1) * x.log_softmax(1)).sum(1)
            label = logits.topk(1, 1).indices.item()
        self._classes = classes
        h = loss.item()
        self._insert(self.pos_cache, label, (v.detach().clone(), h), self.pos_capacity)
        low, high = self.entropy_threshold
        if low < (loss / math.log2(classes)).item() < high:
            self._insert(
                self.neg_cache,
                label,
                (v.detach().clone(), h, probs[0].detach().clone()),
                self.neg_capacity,
            )

    def get_cache(self, negative=False):
        cache = self.neg_cache if negative else self.pos_cache
        if not cache:
            return (None, None)
        keys, values = ([], [])
        for label in sorted(cache):
            for entry in cache[label]:
                keys.append(entry[0])
                values.append(entry[2] if negative else label)
        keys = torch.stack(keys)
        return (keys, torch.stack(values) if negative else torch.tensor(values, device=keys.device))


class TDAAdapter(Adapter):
    def __init__(self):
        super().__init__(None, None, None, update=False)

    @torch.no_grad()
    def forward(self, vis_feat, text_feat, probs, state=None):
        if (
            vis_feat.shape[:2] != (1, 1)
            or text_feat.size(1) != 1
            or probs.shape != (1, 1, len(text_feat), 1)
        ):
            raise ValueError("Expected one image and one view per image and class")
        state.update(
            F.normalize(vis_feat[:, 0], dim=-1),
            probs[:, 0, :, 0],
            logits=state.batch.get("tda_base"),
        )


class _BaseAlignment(Alignment):
    def __init__(self):
        super().__init__(temperature=0.01)

    def _scores(self, v, t):
        if v.shape[:2] != (1, 1) or t.size(1) != 1 or len(t) < 2:
            raise ValueError("Expected one image, at least two classes and single views")
        prototypes = F.normalize(F.normalize(t, dim=-1).mean(1), dim=-1)
        return 100 * F.normalize(v[:, 0], dim=-1) @ prototypes.T.contiguous()

    def forward(self, vis_feat, text_feat, state=None):
        scores = self._scores(vis_feat, text_feat)
        state.batch["tda_base"] = scores
        return scores.softmax(1)[:, None, :, None]


class TDAAlignment(_BaseAlignment):
    def __init__(self, pos_alpha_beta=(2.0, 5.0), neg_alpha_beta=(0.117, 1.0),
                 mask_threshold=(0.03, 1.0)):
        super().__init__()
        self.pos_alpha_beta = tuple(pos_alpha_beta)
        self.neg_alpha_beta = tuple(neg_alpha_beta)
        self.mask_threshold = _interval(mask_threshold)

    @staticmethod
    def cache_logits(features, keys, values, alpha_beta):
        alpha, beta = alpha_beta
        affinity = features @ keys.T
        return alpha * ((-(beta - beta * affinity)).exp() @ values.to(features))

    @torch.no_grad()
    def forward(self, vis_feat, text_feat, state=None):
        logits = self._scores(vis_feat, text_feat)
        query = F.normalize(vis_feat[:, 0], dim=-1)
        keys, labels = state.get_cache()
        if keys is not None:
            values = F.one_hot(labels, num_classes=len(text_feat))
            logits += self.cache_logits(query, keys, values, self.pos_alpha_beta)
        keys, probs = state.get_cache(negative=True)
        if keys is not None:
            low, high = self.mask_threshold
            mask = (probs > low) & (probs < high)
            logits -= self.cache_logits(query, keys, mask, self.neg_alpha_beta)
        state.batch["tda_final"] = logits
        return logits.softmax(1)[:, None, :, None]


class _OfficialInference(Inference):
    def forward(self, images, texts, backbone, state=None):
        self.compute(images, texts, backbone, state=state)
        return state.batch["tda_final"].topk(1, 1).indices[:, 0]
