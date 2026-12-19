import torch
from torch import nn

from ._stages import _schedule
from .predictor.visual_encoding import _batch
from .protocol import Protocol
from .state import State


class TTAPipeline(nn.Module):
    def __init__(self, backbone, predictor, adapter, inference, protocol, state=None):
        super().__init__()
        if not isinstance(protocol, Protocol):
            raise ValueError("Protocol required")
        for component in (backbone, inference, predictor, adapter):
            if not isinstance(component, nn.Module) and component is not None:
                raise ValueError("Expected individual modules")
        if backbone is None or inference is None:
            raise ValueError("Backbone and Inference required")
        self.backbone = backbone
        self.predictor = predictor
        self.adapter = adapter
        self.inference = inference
        self.protocol = protocol
        self.state = State() if state is None else state
        self._vocabulary = None
        self._gradient = False
        self._stages = ()
        if protocol.num_steps:
            if predictor is None or adapter is None:
                raise ValueError("Adaptation requires Predictor and Adapter")
            self._gradient = adapter._optimizer_cls is not None
            self._stages = _schedule(
                predictor.visual_encoding, predictor.textual_encoding,
                predictor.alignment, predictor.selection,
                adapter.objective, adapter.update_op,
            )

    def _initialize(self):
        self.eval()
        optimizer = None
        if self._gradient:
            self.adapter.target(self.backbone, self.predictor, state=self.state)
            params = dict.fromkeys(
                p for root in (self.backbone, self.predictor, self.state)
                for p in root.parameters() if p.requires_grad
            )
            self.adapter._initialize_optimizer(list(params))
            optimizer = self.adapter.optimizer
        self.state._capture(self, optimizer, self.protocol.mode == "episodic")

    def _cycle(self, images, texts):
        with torch.set_grad_enabled(self._gradient):
            for stage in self._stages:
                kwargs = {"state": self.state}
                if stage is not None:
                    kwargs["stage"] = stage
                tensors = self.predictor(images, texts, self.backbone, **kwargs)
                self.adapter(*tensors, **kwargs)

    def forward(self, images, texts):
        _batch(images)
        texts = (texts,) if isinstance(texts, str) else tuple(texts)
        if not texts or any(not isinstance(t, str) for t in texts):
            raise ValueError("Expected nonempty vocabulary of strings")
        if self._gradient and torch.is_inference_mode_enabled():
            raise RuntimeError("Gradient-based adaptation cannot run in inference mode")
        if self._vocabulary is None:
            self._initialize()
            self._vocabulary = texts
        elif self._vocabulary != texts:
            raise ValueError("Class vocabulary or order changed")
        self.state.reset_batch()
        try:
            if self.protocol.mode == "episodic":
                self.state.restore("_episodic")
            for _ in range(self.protocol.num_steps):
                try:
                    self._cycle(images, texts)
                except BaseException:
                    self.adapter._cancel_cycle()
                    raise
            with torch.no_grad():
                return self.inference(images, texts, self.backbone, state=self.state)
        finally:
            self.state.reset_batch()
