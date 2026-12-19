import math

import torch


class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        if not math.isfinite(rho) or rho < 0 or adaptive:
            raise ValueError("Expected nonnegative finite rho and non-adaptive SAM")
        super().__init__(params, dict(rho=rho, **kwargs))
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self._old_params = {}
        self._link()

    def _link(self):
        self.param_groups = self.base_optimizer.param_groups
        self.state = self.base_optimizer.state
        self.defaults.update(self.base_optimizer.defaults)

    @property
    def perturbed(self):
        return bool(self._old_params)

    def state_dict(self):
        if self.perturbed:
            raise RuntimeError("Cannot snapshot perturbed parameters")
        return super().state_dict()

    def load_state_dict(self, state_dict):
        if self.perturbed:
            raise RuntimeError("Cancel SAM before restoring optimizer state")
        self.base_optimizer.load_state_dict(state_dict)
        self._link()

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        if self.perturbed:
            raise RuntimeError("SAM perturbation already active")
        norms = [p.grad.norm(p=2) for group in self.param_groups
                 for p in group["params"] if p.grad is not None]
        if not norms:
            return
        norm = torch.stack([x.to(norms[0].device) for x in norms]).norm(p=2)
        if not torch.isfinite(norm):
            self.cancel_step()
            return
        try:
            for group in self.param_groups:
                scale = group["rho"] / (norm + 1e-12)
                for p in group["params"]:
                    if p.grad is not None:
                        self._old_params[p] = p.detach().clone()
                        p.add_(p.grad * scale.to(p))
            if zero_grad:
                self.zero_grad()
        except BaseException:
            self.cancel_step()
            raise

    @torch.no_grad()
    def restore(self):
        for p, old in self._old_params.items():
            p.copy_(old)
        self._old_params.clear()

    def cancel_step(self):
        self.restore()
        self.zero_grad()

    def second_step(self, zero_grad=False):
        if not self.perturbed:
            raise RuntimeError("SAM requires an active perturbation")
        self.restore()
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()
