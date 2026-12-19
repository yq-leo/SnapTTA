from torch import nn


class Objective(nn.Module):
    def forward(self, vis_feat, text_feat, probs, state=None):
        raise NotImplementedError
