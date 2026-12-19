from torch import nn

from .visual_encoding import _encode


class Prompting(nn.Module):
    def __init__(self, templates="a photo of a {}.", text_transform=None):
        super().__init__()
        self.templates = [templates] if isinstance(templates, str) else list(templates)
        if not self.templates:
            raise ValueError("Empty template list")
        self.text_transform = text_transform

    def forward(self, texts, state=None):
        if isinstance(texts, str):
            texts = [texts]
        if self.text_transform is not None:
            texts = [self.text_transform(t) for t in texts]
        return [[fmt.format(t) for fmt in self.templates] for t in texts]


class TextualEncoding(nn.Module):
    def __init__(self, prompting=None):
        super().__init__()
        self.prompting = prompting

    def forward(self, texts, backbone, state=None):
        if isinstance(texts, str):
            texts = [texts]
        if not texts:
            raise ValueError("Empty vocabulary")
        if self.prompting is None:
            groups = [[t] for t in texts]
        else:
            groups = self.prompting(texts, state=state)
        tokens = backbone.tokenizer([t for row in groups for t in row])
        return _encode(backbone.textual_encoder, tokens, groups)
