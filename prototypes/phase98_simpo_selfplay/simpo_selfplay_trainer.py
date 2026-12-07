"""Training-only, reference-free SimPO for causal 256-way byte LMs.

Contract: forward(model, input_ids) -> [B,T,256] next-byte logits, where
position t predicts byte t+1. Right padding must not affect earlier logits.
No BOS/EOS is inserted. No inference module or reference policy is created.
The verifier and fw128 evaluator are trusted, externally supplied adapters.
"""
from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import math
from typing import Callable, Iterable, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F


@dataclass(frozen=True)
class BytePair:
    prompt: bytes
    chosen: bytes
    rejected: bytes
    is_math: bool = False

    def __post_init__(self):
        for name in ("prompt", "chosen", "rejected"):
            value = getattr(self, name)
            if not isinstance(value, bytes) or not value:
                raise ValueError(f"{name} must be nonempty bytes")
        if self.chosen == self.rejected:
            raise ValueError("chosen and rejected must differ")
        if type(self.is_math) is not bool:
            raise TypeError("is_math must be a frozen boolean label")


@dataclass(frozen=True)
class ByteBatch:
    input_ids: Tensor
    targets: Tensor
    response_mask: Tensor

    def to(self, device):
        return ByteBatch(*(t.to(device) for t in
                           (self.input_ids, self.targets, self.response_mask)))


@dataclass(frozen=True)
class PairedBatch:
    chosen: ByteBatch
    rejected: ByteBatch | None


def _collate_side(pairs: Sequence[BytePair], side: str, max_bytes: int) -> ByteBatch:
    streams = [p.prompt + getattr(p, side) for p in pairs]
    if any(len(s) > max_bytes for s in streams):
        raise ValueError("context overflow: no silent prompt/response truncation")
    width = max(map(len, streams)) - 1
    x = torch.zeros((len(pairs), width), dtype=torch.long)
    y = torch.zeros_like(x)
    mask = torch.zeros_like(x, dtype=torch.bool)
    for i, (p, stream) in enumerate(zip(pairs, streams)):
        n = len(stream) - 1
        x[i, :n] = torch.tensor(list(stream[:-1]), dtype=torch.long)
        y[i, :n] = torch.tensor(list(stream[1:]), dtype=torch.long)
        # Target j is original byte j+1, hence response starts at |prompt|-1.
        mask[i, len(p.prompt)-1:n] = True
    return ByteBatch(x, y, mask)


def collate_pairs(pairs: Sequence[BytePair], *, max_bytes: int,
                  include_rejected: bool = True) -> PairedBatch:
    if not pairs or max_bytes < 2:
        raise ValueError("nonempty batch and max_bytes >= 2 required")
    return PairedBatch(_collate_side(pairs, "chosen", max_bytes),
                       _collate_side(pairs, "rejected", max_bytes)
                       if include_rejected else None)


@dataclass(frozen=True)
class ByteScores:
    mean_logp: Tensor
    nll: Tensor  # pooled chosen-byte CE, not mean of sequence means


def response_scores(logits: Tensor, batch: ByteBatch) -> ByteScores:
    if logits.ndim != 3 or logits.shape != (*batch.targets.shape, 256):
        raise ValueError("expected aligned [B,T,256] logits")
    if not logits.is_floating_point():
        raise TypeError("logits must be floating point")
    if (batch.targets.dtype != torch.long or batch.response_mask.dtype != torch.bool
            or batch.response_mask.shape != batch.targets.shape):
        raise ValueError("invalid targets or response mask")
    counts = batch.response_mask.sum(dim=1)
    if not bool((counts > 0).all()):
        raise ValueError("every response must contain at least one byte")
    # Index FIRST: even NaNs in unused prompt/padding logits cannot enter the loss.
    selected = logits[batch.response_mask].float()
    targets = batch.targets[batch.response_mask]
    logp = F.log_softmax(selected, dim=-1).gather(1, targets[:, None]).squeeze(1)
    if not bool(torch.isfinite(logp).all()):
        raise FloatingPointError("nonfinite response log probability")
    # Avoid nondeterministic CUDA scatter-add for per-sequence reductions.
    # masked_scatter writes disjoint positions; zeros are exact.
    aligned = logp.new_zeros(batch.targets.shape).masked_scatter(batch.response_mask, logp)
    return ByteScores(aligned.sum(dim=1) / counts, -logp.mean())


def native_forward(model: nn.Module, ids: Tensor) -> Tensor:
    return model(ids)


class ByteSimPOLoss(nn.Module):
    """Stateless loss. weight=0 branches before rejected forward or scoring.

    Exact parity is to the supplied native_sft callback (if provided), or to
    the same pooled response-byte CE implementation used by this prototype.
    For integration, inject the actual NexusExpanse SFT path in flag-off mode.
    """
    def __init__(self, beta: float = 2.0, gamma: float = 0.5,
                 lambda_nll: float = 1.0, simpo_weight: float = 1.0):
        super().__init__()
        if not all(math.isfinite(v) for v in (beta, gamma, lambda_nll, simpo_weight)):
            raise ValueError("finite hyperparameters required")
        if beta <= 0 or min(gamma, lambda_nll, simpo_weight) < 0:
            raise ValueError("invalid SimPO hyperparameters")
        self.beta, self.gamma = beta, gamma
        self.lambda_nll, self.simpo_weight = lambda_nll, simpo_weight

    def forward(self, model: nn.Module, batch: PairedBatch, *,
                forward: Callable = native_forward,
                native_sft: Callable | None = None) -> Tensor:
        if self.simpo_weight == 0.0:
            if native_sft is not None:
                return native_sft(model, batch.chosen)
            # Disabled mode ignores lambda_nll: this is the native SFT objective.
            return response_scores(forward(model, batch.chosen.input_ids), batch.chosen).nll
        if batch.rejected is None:
            raise ValueError("active SimPO requires rejected responses")
        w = response_scores(forward(model, batch.chosen.input_ids), batch.chosen)
        l = response_scores(forward(model, batch.rejected.input_ids), batch.rejected)
        if w.mean_logp.shape != l.mean_logp.shape:
            raise ValueError("chosen/rejected pair count mismatch")
        pref = F.softplus(self.gamma - self.beta * (w.mean_logp - l.mean_logp)).mean()
        return self.lambda_nll * w.nll + self.simpo_weight * pref


@contextmanager
def _eval_mode(model: nn.Module):
    modes = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for module, mode in modes:
            module.training = mode


@dataclass(frozen=True)
class SelfPlayTask:
    prompt: bytes
    is_math: bool = False

    def __post_init__(self):
        if not isinstance(self.prompt, bytes) or not self.prompt:
            raise ValueError("nonempty raw-byte prompt required")
        if type(self.is_math) is not bool:
            raise TypeError("is_math must be bool")


@dataclass(frozen=True)
class CollectionReport:
    pairs: tuple[BytePair, ...]
    attempts: int
    verifier_passes: int
    tasks_without_pair: int


def collect_self_play(model: nn.Module, tasks: Iterable[SelfPlayTask], *,
                      sample: Callable[[nn.Module, bytes], bytes],
                      verify: Callable[[bytes, bytes], bool],
                      candidates: int = 4, max_response_bytes: int = 256) -> CollectionReport:
    """Freeze and hash output before training. Select first pass and first fail.

    All N attempts are evaluated; neither a best-of-N score nor a verifier
    exception is silently relabeled as a failed attempt. No donor is supplied.
    A trusted sampler must use only the supplied model. Verifier execution or
    sandboxing is outside this module; never exec untrusted responses here.
    """
    if candidates < 2 or max_response_bytes < 1:
        raise ValueError("need >=2 candidates and a positive response budget")
    pairs, attempts, passes, missing = [], 0, 0, 0
    with _eval_mode(model):
        for task in tasks:
            chosen = rejected = None
            observed = {}
            for _ in range(candidates):
                response = sample(model, task.prompt)
                if not isinstance(response, bytes) or not 0 < len(response) <= max_response_bytes:
                    raise ValueError("sampler returned invalid response")
                result = verify(task.prompt, response)
                if type(result) is not bool:
                    raise TypeError("verifier must return a definite bool")
                if response in observed and observed[response] != result:
                    raise ValueError("inconsistent verifier labels")
                observed[response] = result
                attempts += 1
                passes += int(result)
                if result and chosen is None:
                    chosen = response
                if not result and rejected is None:
                    rejected = response
            if chosen is not None and rejected is not None:
                pairs.append(BytePair(task.prompt, chosen, rejected, task.is_math))
            else:
                missing += 1
    return CollectionReport(tuple(pairs), attempts, passes, missing)


def sample_bytes(model: nn.Module, prompt: bytes, *, max_new_bytes: int,
                 max_context_bytes: int, device, generator: torch.Generator,
                 temperature: float = 1.0, forward: Callable = native_forward,
                 stop: Callable[[bytes], bool] | None = None) -> bytes:
    """Simple no-cache sampler for the prototype, not a production decoder."""
    if (not isinstance(prompt, bytes) or not prompt or max_new_bytes < 1
            or len(prompt) + max_new_bytes > max_context_bytes
            or not math.isfinite(temperature) or temperature <= 0):
        raise ValueError("invalid sampling budget, prompt or temperature")
    out = bytearray()
    with _eval_mode(model):
        for _ in range(max_new_bytes):
            ids = torch.tensor(list(prompt + bytes(out)), device=device, dtype=torch.long)[None]
            logits = forward(model, ids)
            if logits.shape != (*ids.shape, 256):
                raise ValueError("expected causal 256-way byte logits")
            p = (logits[0, -1].float() / temperature).softmax(-1)
            out.append(int(torch.multinomial(p, 1, generator=generator).item()))
            if stop is not None and stop(bytes(out)):
                break
    return bytes(out)


def _cpu_copy(obj):
    if isinstance(obj, Tensor):
        return obj.detach().to(device="cpu", copy=True)
    if isinstance(obj, dict):
        return {k: _cpu_copy(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_cpu_copy(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_cpu_copy(v) for v in obj)
    # Ordinary torch optimizer state contains tensors and immutable scalars.
    if obj is None or isinstance(obj, (int, float, str, bool, torch.dtype, torch.device)):
        return obj
    raise TypeError(f"unsupported checkpoint state: {type(obj).__name__}")


class AnchorDriftError(RuntimeError):
    pass


@dataclass(frozen=True)
class TrainingReport:
    steps: int
    anchor_before: float
    anchor_after: float
    max_anchor_drift: float
    losses: tuple[float, ...]


def train_preferences(model: nn.Module, optimizer: torch.optim.Optimizer,
                      batches: Sequence[Sequence[BytePair]], *,
                      objective: ByteSimPOLoss, fw128: Callable[[nn.Module], float],
                      device, max_bytes: int, max_grad_norm: float = 1.0,
                      bf16: bool = False, forward: Callable = native_forward,
                      native_sft: Callable | None = None) -> TrainingReport:
    """One bounded, frozen schedule. Gate every update against initial fw128.

    On error restore initial persistent model/optimizer state from CPU, clear
    gradients, and raise. Do not replay a consumed scientific trial. No RNG
    rollback, external side-effect rollback, or crash-safe checkpointing.
    Only standard model state_dict/optimizer state supported. fw128 must be
    deterministic, read-only, lower-is-better, and use the canonical evaluator.
    """
    if not batches or any(not b for b in batches):
        raise ValueError("nonempty frozen schedule required")
    if not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("positive finite grad norm required")
    if any(p.grad is not None for p in model.parameters()):
        raise ValueError("start at a clean optimizer boundary (no pending gradients)")
    model_ids = {id(p) for p in model.parameters()}
    opt_params = [p for g in optimizer.param_groups for p in g["params"]]
    if not opt_params or any(id(p) not in model_ids for p in opt_params):
        raise ValueError("optimizer must own only supplied model parameters")
    if not {id(p) for p in model.parameters() if p.requires_grad}.issubset({id(p) for p in opt_params}):
        raise ValueError("freeze excluded parameters or include them in the optimizer")
    device = torch.device(device)
    # Check entire schedule plus each update's consumed prefix before mutation.
    # Integer arithmetic gives an exact cap, including the 15% boundary.
    totals = [0, 0, 0]
    math_totals = [0, 0, 0]
    for pairs in batches:
        for p in pairs:
            for i, n in enumerate((1, len(p.chosen), len(p.rejected))):
                totals[i] += n
                math_totals[i] += n if p.is_math else 0
        if any(100 * m > 15 * n for m, n in zip(math_totals, totals)):
            raise ValueError("math share exceeds 15%")
        if any(len(p.prompt) + max(len(p.chosen), len(p.rejected)) > max_bytes for p in pairs):
            raise ValueError("context overflow")
    def anchor():
        with _eval_mode(model):
            value = float(fw128(model))
        if not math.isfinite(value):
            raise AnchorDriftError("nonfinite fw128")
        return value
    # Preserve state_dict metadata used by versioned module load hooks.
    raw = model.state_dict()
    model_state = type(raw)((k, _cpu_copy(v)) for k, v in raw.items())
    if hasattr(raw, "_metadata"):
        model_state._metadata = _cpu_copy(raw._metadata)
    del raw
    optimizer_state = _cpu_copy(optimizer.state_dict())
    modes = [(m, m.training) for m in model.modules()]
    losses = []
    try:
        initial = current = anchor()
        worst = 0.0
        model.train()
        for pairs in batches:
            batch = collate_pairs(pairs, max_bytes=max_bytes,
                                  include_rejected=objective.simpo_weight != 0.0)
            batch = PairedBatch(batch.chosen.to(device),
                                batch.rejected.to(device) if batch.rejected is not None else None)
            optimizer.zero_grad(set_to_none=True)
            ctx = torch.autocast(device_type=device.type, dtype=torch.bfloat16) if bf16 else nullcontext()
            with ctx:
                loss = objective(model, batch, forward=forward, native_sft=native_sft)
            if loss.ndim != 0 or not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite or nonscalar loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(opt_params, max_grad_norm, error_if_nonfinite=True)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(float(loss.detach()))
            current = anchor()
            drift = current - initial
            worst = max(worst, drift)
            # Decimal-facing boundary comparison avoids 1.01 - 1.0 rounding up.
            if current > initial + 0.01:
                raise AnchorDriftError(f"fw128 drift {drift:.12g} > +0.01; trial rejected")
        return TrainingReport(len(losses), initial, current, worst, tuple(losses))
    except BaseException:
        model.load_state_dict(model_state, strict=True)
        optimizer.load_state_dict(optimizer_state)
        optimizer.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        raise
    finally:
        for module, mode in modes:
            module.training = mode
