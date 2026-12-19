from copy import deepcopy
from dataclasses import dataclass
import weakref

import torch
from torch import nn


def _live(ref):
    obj = ref()
    if obj is None:
        raise RuntimeError("Snapshot resource expired")
    return obj


@dataclass
class _Record:
    ref: weakref.ReferenceType
    value: object
    kind: str

    @torch.no_grad()
    def restore(self):
        obj = _live(self.ref)
        if self.kind == "tensor":
            old = self.value
            if (obj.shape, obj.device, obj.dtype) != (old.shape, old.device, old.dtype):
                raise RuntimeError("Snapshot tensor changed shape, device or dtype")
            obj.copy_(old)
            if isinstance(obj, nn.Parameter):
                obj.grad = None
        elif self.kind == "mode":
            obj.training = self.value
        elif self.kind == "extra":
            obj.set_extra_state(deepcopy(self.value))
        else:
            obj.load_state_dict(deepcopy(self.value))


@dataclass
class _Compact:
    records: list
    bindings: list

    def restore(self):
        for owner, key, ref in self.bindings:
            if getattr(_live(owner), key, None) is not _live(ref):
                raise RuntimeError(f"Replaced snapshot resource {key}")
        for record in self.records:
            record.restore()


def _mutable(root, optimizer):
    params = set()
    if optimizer is not None:
        for group in optimizer.param_groups:
            params.update(group["params"])
    for owner in root.modules():
        for path in getattr(owner, "mutable_modules", ()):
            children = dict(owner.named_modules(remove_duplicate=False))
            child = owner if path == "." else children.get(path)
            if not path or child is None:
                raise ValueError(f"Unknown mutable module {path!r}")
            params.update(child.parameters())
    return params


class State(nn.Module):
    snapshot_targets = ()
    mutable_modules = ()

    def __init__(self):
        super().__init__()
        self.batch = {}
        self._snapshots = {}
        self._references = {}

    def reset_batch(self):
        self.batch.clear()

    def snapshot(self, name, obj):
        if name == "_episodic":
            raise ValueError("Reserved snapshot name")
        ref = weakref.ref(obj)
        self._snapshots[name] = deepcopy(obj.state_dict())
        self._references[name] = ref

    def has_snapshot(self, name):
        return name in self._snapshots

    def delete_snapshot(self, name):
        if name == "_episodic":
            raise ValueError("Reserved snapshot name")
        del self._snapshots[name]
        del self._references[name]

    @torch.no_grad()
    def restore(self, name):
        obj = _live(self._references[name])
        saved = self._snapshots[name]
        if isinstance(saved, _Compact):
            saved.restore()
        else:
            obj.load_state_dict(deepcopy(saved))

    @torch.no_grad()
    def _capture(self, pipeline, optimizer, episodic):
        mutable = _mutable(pipeline, optimizer)
        available = {name: getattr(pipeline, name) for name in
                     ("backbone", "predictor", "adapter", "inference", "state")}
        available["optimizer"] = optimizer
        scopes = {}
        for name in self.snapshot_targets:
            if available.get(name) is None:
                raise ValueError(f"Unavailable snapshot scope {name!r}")
            scopes[name] = available[name]
        if episodic:
            scopes["_episodic"] = pipeline

        cache = {}
        for name, root in scopes.items():
            records = {}
            bindings = []

            def save(obj, kind, read):
                key = (id(obj), kind)
                if key not in cache:
                    cache[key] = _Record(weakref.ref(obj), read(), kind)
                records[key] = cache[key]

            if root is not optimizer:
                for module in root.modules():
                    save(module, "mode", lambda: module.training)
                    for key, value in module.named_parameters(recurse=False, remove_duplicate=False):
                        if value in mutable:
                            bindings.append((weakref.ref(module), key, weakref.ref(value)))
                            save(value, "tensor", lambda: value.detach().clone())
                    for key, value in module.named_buffers(recurse=False, remove_duplicate=False):
                        if key not in module._non_persistent_buffers_set:
                            bindings.append((weakref.ref(module), key, weakref.ref(value)))
                            save(value, "tensor", lambda: value.detach().clone())
                    if type(module).get_extra_state is not nn.Module.get_extra_state:
                        save(module, "extra", lambda: deepcopy(module.get_extra_state()))
            if optimizer is not None and root in (optimizer, pipeline):
                save(optimizer, "optimizer", lambda: deepcopy(optimizer.state_dict()))
            self._snapshots[name] = _Compact(list(records.values()), bindings)
            self._references[name] = weakref.ref(root)
