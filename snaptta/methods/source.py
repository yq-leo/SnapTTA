# Learning Transferable Visual Models From Natural Language Supervision
# https://arxiv.org/abs/2103.00020
from snaptta import Inference, Protocol, TTAPipeline
from snaptta.predictor import Alignment, Prompting, TextualEncoding


class Source(TTAPipeline):
    def __init__(self, backbone, *, template=None, temperature=None):
        inference = _source_inference(
            backbone, template=template, temperature=temperature
        )
        super().__init__(backbone, None, None, inference, Protocol(num_steps=0))


def _source_inference(backbone, *, template=None, temperature=None):
    if template is None:
        template = "a photo of a {}."
    if not isinstance(template, str):
        raise ValueError("Source requires one prompt template")
    backbone.eval().requires_grad_(False)
    if temperature is None:
        temperature = 1 / float(backbone.logit_scale)
    return Inference(
        textual_encoding=TextualEncoding(Prompting(template)),
        alignment=Alignment("cosine", temperature),
    )
