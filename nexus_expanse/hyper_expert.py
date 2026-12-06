"""Low-rank context-conditioned FFN residuals with causal EMA state."""
import math
import torch
from torch import nn


def validate_hyper(rank, decay):
    if type(rank) is not int or not 0 <= rank <= 256:
        raise ValueError("hyper expert rank must be in 0..256")
    if not math.isfinite(decay) or not 0 < decay <= 1:
        raise ValueError("hyper gist decay must be in (0, 1]")


class HyperExpert(nn.Module):
    def __init__(self, dim, rank, decay, seed):
        super().__init__()
        self.decay = decay
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.U = nn.Parameter(torch.empty(dim, rank))
            nn.init.normal_(self.U, std=dim ** -.5)
            self.V = nn.Parameter(torch.zeros(rank, dim))
            self.norm = nn.LayerNorm(dim)
            self.generator = nn.Linear(dim, rank)

    def gist(self, x, state=None):
        """The same FP32 recurrence is used for full sequences and incremental steps."""
        state = x.new_zeros((*x.shape[:-2], x.shape[-1]), dtype=torch.float32) if state is None else state
        states = []
        for current in x.float().unbind(-2):
            state = (1 - self.decay) * state + self.decay * current
            states.append(state)
        return torch.stack(states, dim=-2), state

    def forward(self, x, state=None):
        gist, final = self.gist(x, state)
        gates = self.generator(self.norm(gist.to(self.norm.weight.dtype))).tanh()
        delta = ((x @ self.U) * gates.to(x.dtype)) @ self.V
        return delta, final

    def step(self, x, state):
        delta, final = self(x.unsqueeze(-2), state)
        return delta.squeeze(-2), final


def configure_hyper(model, rank=0, decay=.05):
    validate_hyper(rank, decay)
    if not rank:
        return
    from nexus_expanse.core import NexusExpanseByteCore
    if not isinstance(model, NexusExpanseByteCore):
        raise ValueError("hyper experts require the attention byte backbone")
    for index, layer in enumerate(model.layers):
        if index >= len(model.layers) // 2:
            if hasattr(layer, "hyper"):
                if layer.hyper.V.shape[0] != rank or layer.hyper.decay != decay:
                    raise ValueError("hyper expert configuration disagrees with checkpoint")
            else:
                layer.hyper = HyperExpert(model.dim, rank, decay, torch.initial_seed() + 8600 + index)
    model.hyper_expert_rank, model.hyper_gist_decay = rank, decay
