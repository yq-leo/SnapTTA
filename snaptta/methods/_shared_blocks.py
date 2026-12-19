from copy import deepcopy

import torch
from torch import nn

from snaptta import Adapter, Inference
from snaptta.adapter import Target
from snaptta.predictor import Alignment, Prompting, TextualEncoding, VisualEncoding
from .._stages import _resolve
from ..predictor.visual_encoding import _batch, _encode


def _single_view(v, t, p=None):
    if (v.ndim != 3 or t.ndim != 3 or v.shape[1] != 1 or t.shape[1] != 1
            or v.shape[-1] != t.shape[-1] or v.device != t.device or not len(t)
            or (p is not None and (p.shape != (len(v), 1, len(t), 1) or p.device != v.device))):
        raise ValueError("Expected single-view image and class embeddings on one device")
    return v[:, 0], t[:, 0]


def _unit(x):
    norm = x.norm(dim=-1, keepdim=True)
    return x / torch.where(norm == 0, 1., norm)


class _NormTarget(Target):
    def __init__(self, dual=False, *, train=True):
        towers = ["visual_encoder", "textual_encoder"] if dual else ["visual_encoder"]
        super().__init__(towers, ["layer_norm", "batch_norm", "group_norm"])
        self.train_norms = train

    def __call__(self, backbone, predictor, state=None):
        super().__call__(backbone, predictor, state)
        if self.train_norms:
            for name in self.module:
                for layer in getattr(backbone, name).modules():
                    if isinstance(layer, self._types):
                        layer.train()
                    if isinstance(layer, nn.BatchNorm2d):
                        layer.track_running_stats = False
                        layer.running_mean = layer.running_var = None


class _Pixels(VisualEncoding):
    def __init__(self, amp=True):
        super().__init__()
        self.amp = amp

    def forward(self, images, backbone, state=None):
        data = state.batch if state is not None else {}
        if "pixels" not in data:
            data["pixels"] = torch.stack([backbone.preprocess(x) for x in _batch(images)])
        pixels = data["pixels"]
        cuda = next(backbone.visual_encoder.parameters()).is_cuda
        with torch.autocast("cuda", enabled=self.amp and cuda):
            return _encode(backbone.visual_encoder, pixels, [[None]] * len(pixels), pixels=True)


class _ClassText(TextualEncoding):
    def __init__(self, templates, transform=None):
        super().__init__(Prompting(templates, transform))
        self.register_buffer("_embeddings", None, persistent=False)
        self._key = None

    @torch.no_grad()
    def forward(self, texts, backbone, state=None):
        key = (tuple(texts), tuple(self.prompting.templates),
               tuple((id(p), p._version) for p in backbone.textual_encoder.parameters()))
        if self._key != key:
            encode = super().forward
            with torch.autocast("cuda", enabled=False):
                self._embeddings = torch.cat([encode([c], backbone, state) for c in texts])
            self._key = key
        return self._embeddings


class _FrozenText(_ClassText):
    def forward(self, texts, backbone, state=None):
        raw = super().forward(texts, backbone, state)
        if state is not None:
            state.batch["class_text"] = raw
        with torch.autocast("cuda", enabled=False):
            means = [_unit(group).mean(0) for group in raw]
            return torch.stack([m / m.norm().masked_fill(m.norm() == 0, 1) for m in means])[:, None]


class _ClipScores(Alignment):
    def __init__(self, scale, *, fixed=False):
        super().__init__(temperature=1 / float(scale))
        self.fixed = fixed

    def _logits(self, vis_feat, text_feat, state=None):
        v, t = _single_view(vis_feat, text_feat)
        if state is not None:
            state.batch["raw_visual"] = v
        with torch.autocast("cuda", enabled=v.is_cuda):
            v = _unit(v)
            if not self.fixed:
                t = _unit(t)
            logits = (1 / self.temperature) * v @ t.T
        if state is not None:
            state.batch.update(logits=logits, normalized_text=t)
        return logits[:, None, :, None]


class _PreUpdateInference(Inference):
    def forward(self, images, texts, backbone, state=None):
        if state is None or "pre_predictions" not in state.batch:
            raise RuntimeError("Missing pre-update predictions")
        return state.batch["pre_predictions"]


class _ScaledAdapter(Adapter):
    def __init__(self, objective, target, optimizer, optimizer_kwargs):
        super().__init__(objective, target, optimizer, optimizer_kwargs)
        self.scaler = None

    def get_extra_state(self):
        return None if self.scaler is None else self.scaler.state_dict()

    def set_extra_state(self, state):
        self.scaler = None
        if state is not None:
            self.scaler = torch.cuda.amp.GradScaler()
            self.scaler.load_state_dict(deepcopy(state))

    def forward(self, vis_feat, text_feat, probs, state=None, stage=None):
        if not vis_feat.is_cuda:
            return super().forward(vis_feat, text_feat, probs, state, stage)
        if self.scaler is None:
            self.scaler = torch.cuda.amp.GradScaler(init_scale=1000.)
        self._step(vis_feat, text_feat, probs, state, stage, clear=True)

    def _step(self, vis_feat, text_feat, probs, state, stage, *, clear):
        if clear:
            self.optimizer.zero_grad(set_to_none=True)
        if not len(probs):
            return
        value = _resolve(self.objective, stage)(vis_feat, text_feat, probs, state=state)
        if value.ndim:
            raise ValueError("Expected scalar loss")
        if not value.requires_grad or not torch.isfinite(value):
            self.optimizer.zero_grad(set_to_none=True)
            return
        if self.scaler is None:
            value.backward()
            if self._valid_gradients():
                self.optimizer.step()
            else:
                self.optimizer.zero_grad(set_to_none=True)
        else:
            self.scaler.scale(value).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
