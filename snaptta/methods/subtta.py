# Subspace Alignment for Vision-Language Model Test-time Adaptation
# https://arxiv.org/abs/2601.08139
import math
import torch
from torch.nn import functional as F
from snaptta import Inference, Predictor, Protocol, State, TTAPipeline
from snaptta.adapter import Objective
from ._shared_blocks import _ClipScores, _FrozenText, _NormTarget, _Pixels, _ScaledAdapter, _single_view


class SubTTA(TTAPipeline):
    def __init__(self, backbone, *, num_classes, embedding_dim=None, subspace_rank=256,
                 remove_first_pc=True, cov_momentum=.1, loss_type="mint", ent_scale=.05,
                 lr=.001, weight_decay=.01, optimizer=torch.optim.AdamW, variant="original",
                 template="a photo of a {}.", num_steps=1, mode="online"):
        if variant not in ("original", "independent") or not 0 <= cov_momentum <= 1:
            raise ValueError("Invalid SubTTA configuration")
        roles, objectives = [], []
        if cov_momentum:
            roles.append("alignment")
            objectives.append(SubspaceAlignmentObjective())
        if loss_type != "source":
            roles.append("separation")
            objectives.append(SubspaceSeparationObjective(loss_type, ent_scale))
        v, t = _Pixels(), _FrozenText(template)
        scores = _ClipScores(backbone.logit_scale, fixed=True)
        inference = Inference(v, t, scores)
        if not roles or not num_steps:
            super().__init__(backbone, None, None, inference, Protocol(0, mode))
            return
        if embedding_dim is None:
            embedding_dim = getattr(backbone.visual_encoder, "output_dim", None)
        state = SubTTAState(num_classes, embedding_dim, subspace_rank, remove_first_pc, cov_momentum)
        predictor = SubTTAPredictor(v, t, scores, roles)
        adapter = _SubAdapter(objectives, roles, variant, lr, weight_decay, optimizer)
        super().__init__(backbone, predictor, adapter, inference, Protocol(num_steps, mode), state)


class SubTTAState(State):
    def __init__(self, num_classes, embedding_dim, subspace_rank=256,
                 remove_first_pc=True, cov_momentum=.1, eps=1e-6):
        super().__init__()
        if any(type(n) is not int or n < 1 for n in (num_classes, embedding_dim, subspace_rank)):
            raise ValueError("Invalid subspace dimensions")
        if not 0 <= cov_momentum <= 1 or not math.isfinite(eps) or eps <= 0:
            raise ValueError("Invalid covariance settings")
        if not isinstance(remove_first_pc, bool):
            raise ValueError("Expected Boolean remove_first_pc")
        self.num_classes, self.embedding_dim = num_classes, embedding_dim
        self.start_idx = int(remove_first_pc)
        self.rank = min(subspace_rank, min(num_classes, embedding_dim) - self.start_idx)
        if self.rank < 1:
            raise ValueError("No remaining subspace directions")
        self.alpha, self.eps = cov_momentum, eps
        d = embedding_dim
        self.register_buffer("text_mean", torch.zeros(1, d))
        self.register_buffer("text_basis", torch.zeros(self.rank, d))
        self.register_buffer("text_projector", torch.zeros(d, d))
        self.register_buffer("global_cov", torch.zeros(d, d))
        self.register_buffer("initialized", torch.tensor(False))

    def basis(self, matrix):
        _, _, vh = torch.linalg.svd(matrix.float(), full_matrices=False)
        return vh[self.start_idx:self.start_idx + self.rank]

    @torch.no_grad()
    def initialize_text_subspace(self, text_features, *, normalized=False):
        if (text_features.shape != (self.num_classes, self.embedding_dim)
                or not torch.isfinite(text_features).all()):
            raise ValueError("Invalid text feature shape or values")
        with torch.autocast(text_features.device.type, enabled=False):
            t = text_features.float() if normalized else F.normalize(text_features.float(), dim=-1)
            self.text_mean.copy_(t.mean(0, keepdim=True))
            centered = t - self.text_mean
            self.global_cov.copy_(centered.T @ centered / (len(t) - 1 + self.eps))
            basis = self.basis(centered)
            self.text_basis.copy_(basis)
            self.text_projector.copy_(basis.T @ basis)
            self.initialized.fill_(True)

    def update_covariance(self, features):
        if (features.ndim != 2 or not len(features) or features.shape[1] != self.embedding_dim
                or not torch.isfinite(features).all()):
            raise ValueError("Invalid visual features")
        with torch.autocast(features.device.type, enabled=False):
            x = features.float()
            xc = x - x.mean(0, keepdim=True)
            batch = xc.T @ xc / (len(x) - 1 + self.eps)
            batch = batch + self.eps * torch.eye(x.shape[1], device=x.device, dtype=x.dtype)
            cov = self.alpha * self.global_cov.detach() + (1 - self.alpha) * batch
            self.global_cov.copy_(cov.detach())
            return cov


class SubTTAPredictor(Predictor):
    def __init__(self, visual_encoding, textual_encoding, alignment, stage_roles):
        super().__init__(visual_encoding, textual_encoding, alignment)
        self.stage_roles = tuple(stage_roles)
        if self.stage_roles not in (("alignment",), ("separation",), ("alignment", "separation")):
            raise ValueError("Invalid SubTTA stage order")

    def forward(self, images, texts, backbone, state=None, stage=None):
        role = self.stage_roles[0 if stage is None else stage[0]]
        state.batch.pop("covariance", None)
        t = self.textual_encoding(texts, backbone, state)
        if not state.initialized:
            state.initialize_text_subspace(t[:, 0], normalized=True)
        v = self.visual_encoding(images, backbone, state)
        x, prototypes = _single_view(v, t)
        if role == "alignment":
            state.batch["covariance"] = state.update_covariance(x)
            return v, t, self.alignment(v, t, state)
        with torch.autocast(x.device.type, enabled=False):
            z = F.normalize(x.float() @ state.text_projector, dim=1)
            scores = backbone.logit_scale * (z @ F.normalize(prototypes.float(), dim=1).T)
            return z[:, None], t, scores.softmax(1)[:, None, :, None]


class SubspaceAlignmentObjective(Objective):
    def forward(self, vis_feat, text_feat, probs, state=None):
        cov = state.batch["covariance"]
        with torch.autocast(cov.device.type, enabled=False):
            overlap = state.basis(cov) @ state.text_basis.T
            return -overlap.square().sum() / (state.rank * max(1 - state.alpha, state.eps))


class SubspaceSeparationObjective(Objective):
    def __init__(self, loss_type="mint", ent_scale=.05):
        super().__init__()
        if loss_type not in ("tent", "batclip", "mint") or not math.isfinite(ent_scale):
            raise ValueError("Invalid SubTTA separation settings")
        self.loss_type, self.ent_scale = loss_type, ent_scale

    def forward(self, vis_feat, text_feat, probs, state=None):
        x, _ = _single_view(vis_feat, text_feat, probs)
        with torch.autocast(x.device.type, enabled=False):
            x = x.float()
            if self.loss_type == "tent":
                z = self.ent_scale * x
                return -(z.softmax(1) * z.log_softmax(1)).sum(1).mean()
            labels = probs[:, 0, :, 0].detach().argmax(1)
            classes = labels.unique(sorted=True)
            if len(classes) < 2:
                return x.sum() * 0.
            if self.loss_type == "batclip":
                means = torch.stack([F.normalize(x[labels == c].mean(0), dim=0)
                                     for c in classes.tolist()])
                sim = means @ means.T
                return sim[torch.ones_like(sim, dtype=torch.bool).triu(1)].mean()
            global_mean = x.mean(0)
            per_sample = torch.zeros_like(x)
            for c in classes:
                mask = labels == c
                per_sample[mask] = x[mask].mean(0)
            return (x - per_sample).square().sum(1).mean() - (x - global_mean).square().sum(1).mean()


class _SubAdapter(_ScaledAdapter):
    def __init__(self, objectives, roles, variant, lr, weight_decay, optimizer):
        super().__init__(objectives, _NormTarget(train=False), optimizer,
                         dict(lr=lr, weight_decay=weight_decay))
        self.roles, self.variant = roles, variant

    def forward(self, vis_feat, text_feat, probs, state=None, stage=None):
        i = stage[0] if stage else 0
        if i == 0:
            self.scaler = torch.cuda.amp.GradScaler() if vis_feat.is_cuda else None
        clear = self.variant == "independent" or self.roles[i] == "separation"
        self._step(vis_feat, text_feat, probs, state, stage, clear=clear)
