from torch import nn

from .base import Backbone


class OpenCLIPBackbone(Backbone):
    def __init__(self, arch="ViT-B-16", pretrained="openai"):
        super().__init__()
        import open_clip

        options = {}
        if isinstance(pretrained, str) and pretrained.lower() == "openai":
            url = open_clip.get_pretrained_url(arch, "openai")
            if not url:
                raise ValueError(f"No OpenAI weights available for {arch}")
            pretrained = open_clip.download_pretrained_from_url(url)
            options.update(force_quick_gelu=True, precision="fp16")
        self.backbone, _, self._preprocess = open_clip.create_model_and_transforms(
            model_name=arch, pretrained=pretrained, force_custom_text=True, **options
        )
        if options:
            self.backbone.float().eval()
        self._tokenizer = open_clip.get_tokenizer(arch)
        for tower in (self.visual_encoder, self.textual_encoder):
            if not isinstance(tower, nn.Module) or getattr(tower, "output_tokens", False):
                raise ValueError("Expected a complete tower returning pooled features")

    @property
    def visual_encoder(self):
        return self.backbone.visual

    @property
    def textual_encoder(self):
        return self.backbone.text

    @property
    def preprocess(self):
        return self._preprocess

    @property
    def tokenizer(self):
        return self._tokenizer

    @property
    def logit_scale(self):
        return self.backbone.logit_scale.exp()
