from .._stages import _shape
from ..predictor.base import Predictor


class Inference(Predictor):
    def __init__(self, visual_encoding=None, textual_encoding=None, alignment=None,
                 view_reduction=None):
        super().__init__(visual_encoding, textual_encoding, alignment)
        if any(_shape(x) for x in (self.visual_encoding, self.textual_encoding, self.alignment)):
            raise ValueError("Inference requires scalar components")
        if view_reduction is not None and not callable(view_reduction):
            raise ValueError("Expected a single view reduction")
        self.view_reduction = view_reduction

    def forward(self, images, texts, backbone, state=None):
        _, _, p = self.compute(images, texts, backbone, state=state)
        b, v, c, t = p.shape
        if v > 1 and t > 1:
            raise ValueError("Joint multi-view inference is unsupported")
        if v > 1 or t > 1:
            if self.view_reduction is None:
                raise ValueError("Multiple views require ViewReduction")
            p = self.view_reduction(p, state=state)
            if p.shape != (b, 1, c, 1):
                raise ValueError("Expected a single distribution per image")
        return p[:, 0, :, 0].argmax(-1)
