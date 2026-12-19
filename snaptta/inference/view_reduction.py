import torch

from ..predictor.selection import Selection, _visual


class ViewReduction(Selection):
    def __init__(self, metric="entropy", metric_dim="text", reduction="best"):
        super().__init__(metric, metric_dim, topk=1)
        if reduction not in ("best", "mean", "vote"):
            raise ValueError("Unknown reduction")
        self.reduction = reduction

    def forward(self, probs, state=None):
        batch, visual, classes, textual = probs.shape
        if visual == textual == 1:
            return probs
        if visual > 1 and textual > 1:
            raise ValueError("Joint view reduction is unsupported")
        if self.reduction == "best":
            axis = "visual" if visual > 1 else "textual"
            indices = self._indices(self._scores(probs, axis), axis, batch)
            return _visual(probs, indices) if visual > 1 else probs[..., indices]
        if self.reduction == "vote":
            probs = torch.zeros_like(probs).scatter_(2, probs.argmax(2, keepdim=True), 1)
        return probs.mean(1 if visual > 1 else 3, keepdim=True)
