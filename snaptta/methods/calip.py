# CALIP: Zero-Shot Enhancement of CLIP with Parameter-free Attention
# https://arxiv.org/abs/2209.14169
import math

import torch
from torch.nn import functional as F

from snaptta import Inference, Protocol, TTAPipeline
from snaptta.predictor import Alignment, Prompting, TextualEncoding, VisualEncoding
from ..predictor.visual_encoding import _batch


class CALIP(TTAPipeline):
    def __init__(self, backbone, *, beta_calip=None, temperature=0.01, templates=None):
        alignment = CALIPAlignment(beta_calip, temperature)
        textual = _PromptMean(Prompting(_TEMPLATES if templates is None else templates))
        inference = _OfficialInference
        backbone.eval().requires_grad_(False)
        super().__init__(
            backbone,
            None,
            None,
            inference(CALIPVisualEncoding(), textual, alignment),
            Protocol(num_steps=0),
        )


_TEMPLATES = (
    "itap of a {}.",
    "a bad photo of the {}.",
    "a origami {}.",
    "a photo of the large {}.",
    "a {} in a video game.",
    "art of the {}.",
    "a photo of the small {}.",
)


class CALIPVisualEncoding(VisualEncoding):
    def forward(self, images, backbone, state=None):
        tower = backbone.visual_encoder
        required = (
            "conv1",
            "class_embedding",
            "positional_embedding",
            "ln_pre",
            "transformer",
            "ln_post",
            "proj",
        )
        if (
            any((getattr(tower, k, None) is None for k in required))
            or getattr(tower, "attn_pool", None) is not None
            or getattr(tower, "pool_type", "tok") != "tok"
            or getattr(tower, "input_patchnorm", False)
            or getattr(tower.transformer, "batch_first", False)
        ):
            raise ValueError("CALIP requires a sequence-first CLIP ViT with projected class token")
        if state is None or self.augmentation is not None:
            raise ValueError("CALIP requires batch state and one original image per sample")
        pixels = torch.stack([backbone.preprocess(x) for x in _batch(images)])
        patches = tower.conv1(pixels.to(tower.conv1.weight)).flatten(2).transpose(1, 2)
        token = tower.class_embedding.to(patches).expand(len(patches), 1, -1)
        x = torch.cat((token, patches), 1) + tower.positional_embedding.to(patches)
        x = tower.transformer(tower.ln_pre(x).transpose(0, 1)).transpose(0, 1)
        tokens = F.normalize(tower.ln_post(x) @ tower.proj, dim=-1)
        state.batch["spatial_features"] = tokens[:, 1:]
        return tokens[:, :1]


class _PromptMean(TextualEncoding):
    def forward(self, texts, backbone, state=None):
        raw = super().forward(texts, backbone, state)
        return F.normalize(raw, dim=-1).mean(1, keepdim=True)


class CALIPAlignment(Alignment):
    def __init__(self, beta_calip=None, temperature=0.01):
        super().__init__(temperature=temperature)
        if beta_calip is None:
            beta_calip = (1.12, 0.02)
        if len(beta_calip) != 2 or not all(map(math.isfinite, beta_calip)):
            raise ValueError("Expected two finite attention weights")
        self.beta_calip = tuple(beta_calip)

    def _terms(self, global_features, spatial, prototypes):
        scale = 1 / self.temperature
        baseline = scale * global_features @ prototypes.T
        affinity = 2 * (spatial @ prototypes.T)
        attended_text = spatial.transpose(1, 2) @ affinity.softmax(1)
        attended_image = affinity.softmax(2) @ prototypes
        pooled = attended_image.mean(1) + attended_image.max(1).values
        text_scores = (100 * global_features[:, None] @ attended_text).squeeze(1)
        image_scores = 100 * pooled @ prototypes.T
        return baseline, text_scores, image_scores

    def forward(self, vis_feat, text_feat, state=None):
        patches = None if state is None else state.batch.get("spatial_features")
        if (
            vis_feat.ndim != 3
            or text_feat.ndim != 3
            or vis_feat.size(1) != 1
            or (text_feat.size(1) != 1)
            or (text_feat.size(2) != vis_feat.size(2))
            or (patches is None)
            or (patches.ndim != 3)
            or (not patches.size(1))
            or (patches.shape[::2] != vis_feat.shape[::2])
        ):
            raise ValueError("Expected matching global, spatial and single-prototype features")
        dtype = torch.promote_types(vis_feat.dtype, text_feat.dtype)
        g = vis_feat[:, 0].to(dtype)
        t = text_feat[:, 0].to(g)
        t = F.normalize(t, dim=-1)
        base, text, image = self._terms(g, patches.to(g), t)
        b, c = self.beta_calip
        logits = base + text * b + image * c
        state.batch["calip_logits"] = logits
        return logits.float().softmax(-1)[:, None, :, None]


class _OfficialInference(Inference):
    def forward(self, images, texts, backbone, state=None):
        self.compute(images, texts, backbone, state=state)
        logits = state.batch["calip_logits"]
        return logits.topk(min(5, logits.size(1)), dim=1).indices[:, 0]
