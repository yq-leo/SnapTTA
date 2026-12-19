from torch import nn


class Backbone(nn.Module):
    @property
    def visual_encoder(self):
        raise NotImplementedError

    @property
    def textual_encoder(self):
        raise NotImplementedError

    @property
    def preprocess(self):
        raise NotImplementedError

    @property
    def tokenizer(self):
        raise NotImplementedError

    @property
    def logit_scale(self):
        raise NotImplementedError
