import torch
from torch import nn

from .._stages import _register, _resolve


class Adapter(nn.Module):
    def __init__(self, objective, target, optimizer, optimizer_kwargs=None, update=True):
        super().__init__()
        self.objective = _register(objective)
        self.target = target
        self._optimizer_cls = optimizer
        self.optimizer_kwargs = dict(optimizer_kwargs or {})
        self.optimizer = None
        self.update_op = _register(update)
        if "params" in self.optimizer_kwargs or isinstance(optimizer, torch.optim.Optimizer):
            raise ValueError("Supply an optimizer class without parameters")

    def _initialize_optimizer(self, params):
        if not params:
            raise ValueError("Target selected no trainable parameters")
        self.optimizer = self._optimizer_cls(params, **self.optimizer_kwargs)

    def _valid_gradients(self):
        finite = []
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p.grad is not None:
                    grad = p.grad.coalesce().values() if p.grad.is_sparse else p.grad
                    finite.append(torch.isfinite(grad).all())
        return bool(finite) and bool(torch.stack(finite).all())

    def update(self, loss, state=None, stage=None):
        op = _resolve(self.update_op, stage)
        if op is True:
            if loss is not None:
                self.optimizer.step()
        elif op is not False:
            op(self.optimizer, loss, state=state)

    def forward(self, vis_feat, text_feat, probs, state=None, stage=None):
        self.optimizer.zero_grad(set_to_none=True)
        loss = None
        if len(probs):
            objective = _resolve(self.objective, stage)
            value = objective(vis_feat, text_feat, probs, state=state)
            if value.ndim:
                raise ValueError("Objective must return a scalar")
            if value.requires_grad and torch.isfinite(value):
                value.backward()
                if self._valid_gradients():
                    loss = value.detach()
        if loss is None:
            self.optimizer.zero_grad(set_to_none=True)
        kwargs = {} if stage is None else {"stage": stage}
        self.update(loss, state=state, **kwargs)

    def _cancel_cycle(self):
        if self.optimizer is not None:
            try:
                cancel = getattr(self.optimizer, "cancel_step", None)
                if cancel is not None:
                    cancel()
            finally:
                self.optimizer.zero_grad(set_to_none=True)
