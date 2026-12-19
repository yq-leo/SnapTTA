from torch import nn

from .._stages import _register, _resolve
from .alignment import Alignment
from .selection import _visual
from .textual_encoding import TextualEncoding
from .visual_encoding import VisualEncoding


class Predictor(nn.Module):
    def __init__(self, visual_encoding=None, textual_encoding=None, alignment=None,
                 selection=None):
        super().__init__()
        self.visual_encoding = VisualEncoding() if visual_encoding is None else _register(visual_encoding)
        self.textual_encoding = TextualEncoding() if textual_encoding is None else _register(textual_encoding)
        self.alignment = Alignment() if alignment is None else _register(alignment)
        self.selection = _register(selection)

    def compute(self, images, texts, backbone, state=None, stage=None):
        visual = _resolve(self.visual_encoding, stage)(images, backbone, state=state)
        textual = _resolve(self.textual_encoding, stage)(texts, backbone, state=state)
        probs = _resolve(self.alignment, stage)(visual, textual, state=state)
        return visual, textual, probs

    def forward(self, images, texts, backbone, state=None, stage=None):
        kwargs = {} if stage is None else {"stage": stage}
        v, t, p = self.compute(images, texts, backbone, state=state, **kwargs)
        selection = _resolve(self.selection, stage)
        if selection is None:
            return v, t, p
        idx = selection(p, state=state)
        if selection.axis == "samples":
            return v[idx], t, p[idx]
        if selection.axis == "textual":
            return v, t[:, idx], p[..., idx]
        return _visual(v, idx), t, _visual(p, idx)
