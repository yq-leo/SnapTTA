# WATT: Weight Average Test-Time Adaptation of CLIP
# https://arxiv.org/abs/2406.13875
import torch
from torch import nn

from snaptta import Adapter, Inference, Predictor, Protocol, State, TTAPipeline
from snaptta.adapter import Objective, Target
from snaptta.predictor import Prompting, TextualEncoding, VisualEncoding
from ..predictor.visual_encoding import _batch, _encode


class WATT(TTAPipeline):
    def __init__(self, backbone, *, avg_type=None, templates=None, inference_templates=None,
                 reps=None, meta_reps=None, lr=None, mode=None):
        components = _watt_components(
            backbone,
            avg_type=avg_type,
            templates=templates,
            inference_templates=inference_templates,
            reps=reps,
            meta_reps=meta_reps,
            lr=lr,
            mode=mode,
        )
        super().__init__(backbone, *components, state=WATTState())


TEMPLATES = (
    "a photo of a {}",
    "itap of a {}",
    "a bad photo of the {}.",
    "a origami {}.",
    "a photo of the large {}.",
    "a {} in a video game.",
    "art of the {}.",
    "a photo of the small {}.",
)


def _unit(x):
    return x / x.norm(dim=-1, keepdim=True)


class WATTState(State):
    @staticmethod
    def parameters_for_average(backbone):
        encoder = backbone.visual_encoder
        selected = {
            p
            for layer in encoder.modules()
            if isinstance(layer, nn.LayerNorm)
            for p in layer.parameters(recurse=False)
            if p.requires_grad
        }
        if not selected:
            raise ValueError("Expected trainable visual LayerNorm parameters")
        return {k: p for k, p in encoder.named_parameters() if p in selected}

    @torch.no_grad()
    def collect_weights(self, backbone):
        return {k: p.clone() for k, p in self.parameters_for_average(backbone).items()}

    @torch.no_grad()
    def restore_weights(self, backbone, weights):
        params = self.parameters_for_average(backbone)
        if params.keys() != weights.keys() or any(
            (p.shape != weights[k].shape for k, p in params.items())
        ):
            raise ValueError("Incompatible LayerNorm snapshot")
        for k, p in params.items():
            p.copy_(weights[k])

    @staticmethod
    def average_weights(branches):
        return {k: sum((branch[k] for branch in branches)) / len(branches) for k in branches[0]}


class _WeightAverageUpdate:
    def __init__(self, num_templates, reps, avg_type):
        if avg_type not in ("parallel", "sequential"):
            raise ValueError("Expected parallel or sequential")
        self.parallel = avg_type == "parallel"
        self.num_templates, self.reps = (num_templates, reps)

    def __call__(self, optimizer, loss, state=None):
        data = state.batch
        k, r = data["stage"]
        if loss is not None:
            optimizer.step()
        if r + 1 != self.reps:
            return
        backbone = data["backbone"]
        data["branches"].append(state.collect_weights(backbone))
        if k + 1 == self.num_templates:
            state.restore_weights(backbone, state.average_weights(data["branches"]))
            data["round"] += 1
            data["branches"].clear()
        elif self.parallel:
            self._restore_branch(optimizer, state)

    def _restore_branch(self, optimizer, state):
        data = state.batch
        state.restore_weights(data["backbone"], data["base"])


class WATTUpdate(_WeightAverageUpdate):
    def _restore_branch(self, optimizer, state):
        super()._restore_branch(optimizer, state)
        if state.batch["round"] == 0:
            optimizer.state.clear()


class _Pixels(VisualEncoding):
    def forward(self, images, backbone, state=None):
        if "pixels" not in state.batch:
            state.batch["pixels"] = torch.stack([backbone.preprocess(x) for x in _batch(images)])
        x = state.batch["pixels"]
        return _encode(backbone.visual_encoder, x, [[None]] * len(x), pixels=True)


class WATTPredictor(Predictor):
    def __init__(self, visual, text, count, reps):
        super().__init__(visual, [[text] for _ in range(count)])
        self.count, self.reps = (count, reps)

    def _begin(self, texts, backbone, state, stage):
        k, r = stage
        if not (0 <= k < self.count and 0 <= r < self.reps):
            raise ValueError("Invalid template stage")
        data = state.batch
        data.update(stage=stage, backbone=backbone, template_count=self.count)
        if stage == (0, 0):
            data.update(base=state.collect_weights(backbone), branches=[])
            data.setdefault("round", 0)
        with torch.no_grad():
            if "templates" not in data:
                from .._stages import _resolve

                data["templates"] = _unit(
                    _resolve(self.textual_encoding, stage)(texts, backbone, state)
                )
            return data["templates"][:, k]

    def forward(self, images, texts, backbone, state=None, stage=None):
        text = self._begin(texts, backbone, state, stage)
        data = state.batch
        with torch.no_grad():
            v = _unit(self.visual_encoding(images, backbone, state)[:, 0])
            logits = 100 * v @ text.T
            probs = logits.softmax(1)
            data["labels"] = probs.topk(1, dim=1).indices[:, 0]
        raw = self.visual_encoding(images, backbone, state)
        return (raw, text[:, None], probs[:, None, :, None])


class WATTObjective(Objective):
    def __init__(self, *, temperature=0.01, target_temperature=0.01):
        super().__init__()
        if not temperature > 0 or not target_temperature > 0:
            raise ValueError("Temperatures must be positive")
        self.temperature, self.target_temperature = (temperature, target_temperature)

    def relational_loss(self, v, text, *, normalized=False, scale=None):
        if not normalized:
            text = _unit(text)
        return self._relational(_unit(v), text, scale)

    def _relational(self, v, text, scale=None):
        if scale is None:
            scale = 1 / self.temperature
        logits = scale * text @ v.T
        targets = ((v @ v.T + text @ text.T) / 2 / self.target_temperature).softmax(-1)
        return (-targets.T * logits.T.log_softmax(-1)).sum(1).mean()

    def forward(self, vis_feat, text_feat, probs, state=None):
        data = state.batch
        selected = text_feat[data["labels"], 0]
        return self.relational_loss(
            vis_feat[:, 0], selected, normalized=True, scale=data["backbone"].logit_scale
        )


class _Inference(Inference):
    def forward(self, images, texts, backbone, state=None):
        v = _unit(self.visual_encoding(images, backbone, state)[:, 0])
        raw = self.textual_encoding(texts, backbone, state)
        prototypes = _unit(_unit(raw).mean(1))
        scores = 100 * v @ prototypes.T
        return scores.softmax(1).topk(1, dim=1).indices[:, 0]


def _validate_schedule(reps, meta_reps, templates, inference_templates):
    if any(type(x) is not int or x < 1 for x in (reps, meta_reps)):
        raise ValueError("Expected positive repetition counts")
    if any(not group or isinstance(group, str) for group in (templates, inference_templates)):
        raise ValueError("Expected nonempty template sequences")


def _watt_components(backbone, *, avg_type=None, templates=None, inference_templates=None,
                     reps=None, meta_reps=None, lr=None, mode=None):
    templates = TEMPLATES if templates is None else templates
    inference_templates = templates if inference_templates is None else inference_templates
    reps = 2 if reps is None else reps
    meta_reps = 5 if meta_reps is None else meta_reps
    avg_type = "sequential" if avg_type is None else avg_type
    mode = "episodic" if mode is None else mode
    lr = 0.0001 if lr is None else lr
    _validate_schedule(reps, meta_reps, templates, inference_templates)
    backbone.eval().requires_grad_(False)
    visual = _Pixels()
    text = TextualEncoding(Prompting(list(templates)))
    predictor = WATTPredictor(visual, text, len(templates), reps)
    update = WATTUpdate(len(templates), reps, avg_type)
    adapter = Adapter(
        WATTObjective(), Target("visual_encoder", "layer_norm"), torch.optim.Adam,
        dict(lr=lr, eps=1e-8), update=[[update] * reps],
    )
    inference = _Inference(visual, TextualEncoding(Prompting(list(inference_templates))))
    return predictor, adapter, inference, Protocol(meta_reps, mode)
