"""Prompt-local low-rank updates for the unified attention decoder."""

from contextlib import contextmanager
from dataclasses import dataclass
import math

import torch
from torch.nn import functional as F

from nexus_expanse.boundary_compute import training_forward
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.substrate import DirectMonarchLinear


@dataclass(frozen=True)
class TTTOptions:
    steps: int = 0
    rank: int = 8
    lr: float = 1e-3

    def __post_init__(self):
        if type(self.steps) is not int or not 0 <= self.steps <= 64:
            raise ValueError("TTT steps must be an integer in 0..64")
        if type(self.rank) is not int or not 1 <= self.rank <= 64:
            raise ValueError("TTT rank must be an integer in 1..64")
        if not math.isfinite(self.lr) or self.lr <= 0:
            raise ValueError("TTT learning rate must be finite and positive")


class _Projection:
    def __init__(self, inputs, outputs, rank, generator, device):
        self.a = (torch.randn(rank, inputs, generator=generator) * 0.02).to(device).requires_grad_()
        self.b = torch.zeros(outputs, rank, device=device).requires_grad_()

    def __call__(self, raw):
        return F.linear(F.linear(raw.float(), self.a), self.b).to(raw.dtype)

    def add(self, _module, inputs, output):
        return output + self(inputs[0]).to(output.dtype)


class PromptAdapter:
    """Low-rank factors live outside the backbone state dict and snapshot."""

    def __init__(self, model, rank):
        if not isinstance(model, NexusExpanseByteCore) or model.training:
            raise ValueError("TTT requires a unified attention snapshot in evaluation mode")
        if any(parameter.requires_grad for parameter in model.parameters()):
            raise ValueError("TTT requires frozen base weights")
        # Dense snapshots have no boundary cut. Their final six layers are the upper stack.
        self.start = model.boundary_upper_start if model.boundary_gate is not None else max(0, len(model.layers) - 6)
        self.projections = []
        generator = torch.Generator().manual_seed(0)
        for layer in model.layers[self.start:]:
            width = layer.attn.embed_dim
            up = layer.ffn.fc1
            hidden = up.out_dim if isinstance(up, DirectMonarchLinear) else up.out_features
            self.projections.append(tuple(
                _Projection(inputs, outputs, rank, generator, model.emb.weight.device)
                for inputs, outputs in ((width, 3 * width), (width, width), (width, hidden), (hidden, width))
            ))

    @contextmanager
    def attach(self, model):
        handles, layers = [], []
        try:
            for layer, (qkv, out, up, down) in zip(model.layers[self.start:], self.projections, strict=True):
                if layer.qkv_adapter is not None:
                    raise ValueError("an adapter is already attached")
                layer.qkv_adapter = qkv
                layers.append(layer)
                for module, projection in ((layer.attn.out_proj, out), (layer.ffn.fc1, up), (layer.ffn.fc2, down)):
                    handles.append(module.register_forward_hook(projection.add))
            yield
        finally:
            for handle in handles:
                handle.remove()
            for layer in layers:
                layer.qkv_adapter = None

    def parameters(self):
        return [value for group in self.projections for projection in group for value in (projection.a, projection.b)]


def fit(model, prompt, options):
    """Fit only the observed window, with the last observed byte as the final label."""
    if not isinstance(model, NexusExpanseByteCore):
        raise ValueError("TTT requires a unified attention snapshot")
    if type(prompt) is not bytes or not prompt:
        raise ValueError("TTT requires a nonempty raw-byte prompt")
    if not options.steps or len(prompt) < 2:
        return None
    with torch.inference_mode(False), torch.enable_grad():
        adapter = PromptAdapter(model, options.rank)
        raw = torch.tensor([list(prompt[-(model.max_seq_len + 1):])], device=model.emb.weight.device)
        inputs, targets = raw[:, :-1], raw[:, 1:]
        parameters = adapter.parameters()
        # Zero B makes the initial low-rank residual exactly zero.
        optimizer = torch.optim.Adam(parameters, lr=options.lr)
        with adapter.attach(model):
            for _ in range(options.steps):
                optimizer.zero_grad(set_to_none=True)
                if model.boundary_gate is None:
                    logits = model.forward_neural(inputs)[0]
                else:
                    logits = training_forward(model, inputs, pad_eval=False)[0]
                loss = F.cross_entropy(logits.float().reshape(-1, 256), targets.reshape(-1))
                if not bool(torch.isfinite(loss)):
                    raise ValueError("nonfinite TTT loss")
                loss.backward()
                optimizer.step()
        for parameter in parameters:
            parameter.grad = None
            parameter.requires_grad_(False)
        if not all(bool(torch.isfinite(parameter).all()) for parameter in parameters):
            raise ValueError("nonfinite TTT adapter")
    return adapter


@contextmanager
def adapted_runtime(runtime, prompt, options, adapter=None, *, fitted=False):
    if not options.steps:
        yield runtime
        return
    model = getattr(runtime.stream, "model", None)
    if not fitted:
        adapter = fit(model, prompt, options)
    deep_calls = runtime.reader.deep_calls
    runtime.reset_context()
    try:
        if adapter is None:
            yield runtime
        else:
            with adapter.attach(model):
                yield runtime
    finally:
        runtime.reset_context()
        runtime.reader.deep_calls = deep_calls
