"""Shared-readout Soft-MTP and exact greedy lookahead over byte IDs."""

import math

import torch
from torch import nn
from torch.nn import functional as F

MAX_PROJECTION_PARAMETERS = 2_780_000
OPTIONS = ("soft_mtp_horizon", "soft_mtp_weight", "soft_mtp_mode")


def validate(horizon, weight, mode):
    if type(horizon) is not int or horizon < 1:
        raise ValueError("soft MTP horizon must be a positive integer")
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("soft MTP weight must be finite and nonnegative")
    if mode not in ("soft", "hard"):
        raise ValueError("soft MTP mode must be soft or hard")


def projections(width, context, horizon):
    rank = min(width, 16)
    if horizon > context or (horizon - 1) * 2 * width * rank > MAX_PROJECTION_PARAMETERS:
        raise ValueError("soft MTP horizon exceeds the context or projection parameter budget")
    result = nn.ModuleList()
    for _ in range(1, horizon):
        head = nn.Sequential(nn.Linear(width, rank, bias=False), nn.Linear(rank, width, bias=False))
        nn.init.zeros_(head[1].weight)
        result.append(head)
    return result


def _recover_gradient(hidden, teacher_probs, targets, weight, dtype):
    # The reference CE gradient, expressed in hidden space. Routing its
    # negative only into the draft features leaves the shared readout on CE,
    # as in Soft-MTP. The teacher and readout have no correction gradient.
    with torch.no_grad(), torch.autocast(hidden.device.type, enabled=False):
        probs = teacher_probs.clone()
        probs.scatter_add_(-1, targets.unsqueeze(-1), -torch.ones_like(targets, dtype=probs.dtype).unsqueeze(-1))
        residual = F.linear(probs, weight.to(dtype).float().T)
    return ((hidden.detach() - hidden).float() * residual).sum(-1)


def auxiliary_loss(model, hidden, next_logits, targets, keep, *, reduction):
    """Average offsets over next-byte target count, masking unavailable futures."""
    weight = model.readout_weight
    total = hidden.new_zeros((), dtype=torch.float32)
    teacher_probs = next_logits.detach().float().softmax(-1) if model.soft_mtp_mode == "soft" else None
    for shift, project in enumerate(model.mtp_proj, 1):
        states = hidden[:, :-shift]
        target = targets[:, shift:]
        valid = keep[:, shift:]
        draft = states + project(states)
        logits = F.linear(draft, weight)
        ce = F.cross_entropy(logits.float().flatten(0, 1), target.flatten(), reduction="none").view_as(target)
        if teacher_probs is not None:
            ce = ce + _recover_gradient(draft, teacher_probs[:, shift:], target, weight, logits.dtype)
        total = total + (ce * valid).sum()
    if reduction == "mean":
        total = total / keep.sum().clamp_min(1)
    return total * (model.soft_mtp_weight / len(model.mtp_proj))


@torch.inference_mode()
def speculative_continuation(runtime, forecast, length, choose):
    """Verify one draft block at a time and commit only its greedy prefix."""
    from nexus_expanse.boundary_compute import BoundaryKVCache

    cache = runtime.stream
    if (not isinstance(cache, BoundaryKVCache) or cache.model.mtp_proj is None
            or cache.last_hidden is None or runtime.reader.pending is not None
            or runtime.reader.minimum_probability < 2):
        raise ValueError("speculative MTP requires an awake boundary snapshot with enabled MTP")
    output = bytearray()
    blocks, drafted = 0, 0
    while len(output) < length:
        count = min(cache.model.soft_mtp_horizon, length - len(output))
        first = choose(forecast.mixed, output)
        draft = bytes([first, *cache.model.draft_bytes(cache.last_hidden, count - 1)])
        scores, commit = cache.forward_block(draft)
        accepted = 0
        for byte, logits in zip(draft, scores, strict=True):
            if byte != choose(forecast.mixed, output):
                break
            output.append(byte)
            runtime.reader._record_event(byte)
            runtime.reader.previous = byte
            runtime.reader.deep_calls += 1
            runtime._history.append(byte)
            forecast = runtime._forecast(logits.double().softmax(0))
            accepted += 1
        commit(accepted)
        drafted += count
        blocks += 1
    return bytes(output), dict(verification_blocks=blocks, drafted_bytes=drafted, accepted_bytes=len(output),
                               mean_accepted_bytes_per_forward=len(output) / blocks)
