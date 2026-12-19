from torch import nn


_NORMS = {
    "layer_norm": (nn.LayerNorm,),
    "batch_norm": (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm),
    "group_norm": (nn.GroupNorm,),
}


class Target:
    def __init__(self, module=None, layers="full"):
        if module is None:
            module = []
        if isinstance(module, str):
            module = [module]
        if not isinstance(module, list) or any(not isinstance(x, str) or not x for x in module):
            raise ValueError("Expected target path or list of paths")
        self.module = tuple(module)
        self.layers = layers
        if layers != "full":
            names = [layers] if isinstance(layers, str) else layers
            if not isinstance(names, list) or not names or any(x not in _NORMS for x in names):
                raise ValueError("Unknown normalization scope")
            self._types = tuple(cls for name in set(names) for cls in _NORMS[name])

    def __call__(self, backbone, predictor, state=None):
        for root in (backbone, predictor, state):
            if root is not None:
                root.requires_grad_(False)
        for path in self.module:
            if path in ("visual_encoder", "textual_encoder"):
                tower = getattr(backbone, path)
                if self.layers == "full":
                    tower.requires_grad_(True)
                else:
                    for layer in tower.modules():
                        if isinstance(layer, self._types):
                            for key, param in layer.named_parameters(recurse=False):
                                if key in ("weight", "bias"):
                                    param.requires_grad_(True)
                continue
            root = state if path.startswith("state.") else predictor
            name = path.removeprefix("state.")
            if root is not None and name:
                resources = dict(root.named_modules(remove_duplicate=False))
                resources.update(root.named_parameters(remove_duplicate=False))
                if name in resources:
                    resources[name].requires_grad_(True)
                    continue
            raise ValueError(f"Unknown adaptation target {path!r}")
