"""Training-only future byte heads and target masking."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def attach(model, horizon, weight):
    if horizon == 1:
        return
    if type(horizon) is not int or not 1 <= horizon <= getattr(model, "max_seq_len", 4096):
        raise ValueError("MTP horizon must fit the context")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("MTP weight must be finite and nonnegative")
    if horizon > 1:
        model.mtp_heads = nn.ModuleList(nn.Linear(model.dim, 256) for _ in range(horizon - 1))
        model.mtp_heads.to(model.emb.weight.device)
        model.mtp_weight = weight


def auxiliary_loss(model, hidden, batch, keep, reduction):
    losses = []
    for offset, head in enumerate(model.mtp_heads, 1):
        valid = keep[:, offset:]
        if valid.any():
            logits = head(hidden[:, :-offset])
            losses.append(F.cross_entropy(logits[valid], batch[:, offset + 1:][valid]))
    if not losses:
        return hidden.sum() * 0
    loss = torch.stack(losses).mean() * model.mtp_weight
    return loss * keep.sum() if reduction == "sum" else loss


def trunk_state(state):
    return {key: value for key, value in state.items() if not key.startswith("mtp_heads.")}
