import math

import torch
from torch import nn
from torch.nn import functional as F


class Alignment(nn.Module):
    def __init__(self, metric="cosine", temperature=0.01):
        super().__init__()
        if not callable(metric) and metric not in ("cosine", "dot", "euclidean"):
            raise ValueError("Unknown similarity metric")
        if temperature is None or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("Expected finite positive temperature")
        self.metric = metric
        self.temperature = temperature

    def similarity(self, vis_feat, text_feat, state=None):
        if callable(self.metric):
            return self.metric(vis_feat, text_feat)
        dtype = torch.promote_types(vis_feat.dtype, text_feat.dtype)
        vis_feat, text_feat = vis_feat.to(dtype), text_feat.to(dtype)
        if self.metric == "euclidean":
            return -torch.cdist(vis_feat.flatten(0, 1), text_feat.flatten(0, 1)).reshape(
                *vis_feat.shape[:2], *text_feat.shape[:2]
            )
        if self.metric == "cosine":
            vis_feat = F.normalize(vis_feat, dim=-1)
            text_feat = F.normalize(text_feat, dim=-1)
        return torch.einsum("bkd,cld->bkcl", vis_feat, text_feat)

    def _logits(self, vis_feat, text_feat, state=None):
        if (self.metric == "cosine" and type(self).similarity is Alignment.similarity
                and vis_feat.dtype == text_feat.dtype == torch.float16):
            visual = F.normalize(vis_feat, dim=-1) * (1 / self.temperature)
            textual = F.normalize(text_feat, dim=-1)
            return torch.einsum("bkd,cld->bkcl", visual, textual)
        return self.similarity(vis_feat, text_feat, state=state) / self.temperature

    def forward(self, vis_feat, text_feat, state=None):
        return self._logits(vis_feat, text_feat, state=state).softmax(dim=2)
