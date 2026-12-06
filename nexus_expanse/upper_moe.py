"""Full-width cloned experts with native causal gating and top-k dispatch."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def validate(experts, top_k, balance):
    if type(experts) is not int or not 0 <= experts <= 64:
        raise ValueError("upcycle experts must be in 0..64")
    if type(top_k) is not int or top_k < 1 or (experts and top_k > experts):
        raise ValueError("upcycle top-k must be positive and at most the expert count")
    if not math.isfinite(balance) or balance < 0:
        raise ValueError("upcycle balance coefficient must be finite and nonnegative")


class SparseUpperFFN(nn.Module):
    """Stateless token routing over full dense FFNs, with stable evaluation tiles."""

    def __init__(self, source, experts, top_k, balance):
        super().__init__()
        if not isinstance(source.fc1, nn.Linear) or not isinstance(source.fc2, nn.Linear):
            raise ValueError("sparse upcycling requires dense FFN projections")
        self.dim, self.hidden_dim = source.fc1.in_features, source.fc1.out_features
        self.top_k, self.balance = top_k, balance
        self.enable_skip, self.target_skip_rate = source.enable_skip, source.target_skip_rate
        self.gate_proj = source.gate_proj
        self.register_buffer("tau_eval", source.tau_eval)
        device, dtype = source.fc1.weight.device, source.fc1.weight.dtype
        affine = dict(device=device, dtype=dtype)
        self.router = nn.Linear(self.dim, experts, bias=False, **affine)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(self.dim, self.hidden_dim, **affine), nn.SiLU(),
                          nn.Linear(self.hidden_dim, self.dim, **affine)) for _ in range(experts)
        )
        with torch.no_grad():
            self.router.weight.zero_()
            state = {"0.weight": source.fc1.weight, "0.bias": source.fc1.bias,
                     "2.weight": source.fc2.weight, "2.bias": source.fc2.bias}
            for expert in self.experts:
                expert.load_state_dict(state)

    def gate_scores(self, h):
        return self.gate_proj(h.detach()).squeeze(-1)

    def routing(self, rows):
        logits = self.router(rows).float()
        selected = logits.argsort(dim=-1, descending=True, stable=True)[:, :self.top_k]
        weights = logits.gather(1, selected).softmax(-1)
        return logits, weights, selected

    def _routed(self, rows, *, scalar=False):
        logits, weights, selected = self.routing(rows)
        flat = selected.flatten()
        counts = flat.bincount(minlength=len(self.experts))
        order = flat.argsort(stable=True)
        grouped = rows.index_select(0, order // self.top_k).split(counts.tolist())
        outputs = []
        for expert, group in zip(self.experts, grouped, strict=True):
            if not group.shape[0]:
                continue
            if self.training or scalar:
                outputs.append(expert(group))
            else:
                outputs.extend(expert(F.pad(tile, (0, 0, 0, 32 - len(tile))))[:len(tile)]
                               for tile in group.split(32))
        packed = torch.cat(outputs)
        values = torch.empty_like(packed).index_copy(0, order, packed).view(len(rows), self.top_k, self.dim)
        # Center on the first selected expert so identical experts reduce
        # exactly to their shared dense output, independent of top-k weights.
        reference = values[:, 0]
        offset = (values.float() - reference.float()[:, None]) * weights[:, :, None]
        result = reference + offset.sum(1).to(reference.dtype)
        balance = logits.new_zeros(())
        if self.training and self.balance:
            load = counts.float() / flat.numel()
            balance = len(self.experts) * (logits.softmax(-1).mean(0) * load).sum() * self.balance
        return result, balance

    def project(self, hidden):
        shape = hidden.shape
        rows = hidden.reshape(-1, self.dim)
        if not self.training and len(rows) != 1:
            # Match the native gated/streaming GEMM geometry across prefixes.
            chunks = [self._routed(F.pad(tile, (0, 0, 0, 32 - len(tile))))[0][:len(tile)]
                      for tile in rows.split(32)]
            return torch.cat(chunks).reshape(shape)
        return self._routed(rows, scalar=not self.training)[0].reshape(shape)

    def forward_with_balance(self, hidden, valid_length, valid_rows=None):
        scores = self.gate_scores(hidden)
        deep = scores >= self.tau_eval if self.enable_skip else torch.ones_like(scores, dtype=torch.bool)
        if valid_length is not None:
            deep[:, valid_length:] = False
        if valid_rows is not None:
            deep = deep & valid_rows
        out = torch.zeros_like(hidden)
        balance = hidden.new_zeros((), dtype=torch.float32)
        if bool(deep.any()):
            selected = hidden[deep]
            if self.training:
                values, balance = self._routed(selected)
            else:
                # Native dense evaluation uses the fixed tile even for one
                # active row. Boundary inference calls project on a scalar.
                values = torch.cat([self._routed(F.pad(tile, (0, 0, 0, 32 - len(tile))))[0][:len(tile)]
                                    for tile in selected.split(32)])
            out[deep] = values.to(out.dtype)
        return out, scores, deep, balance

    def forward(self, hidden, valid_length=None):
        return self.forward_with_balance(hidden, valid_length)[:3]
