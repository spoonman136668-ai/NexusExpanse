"""Training-free, boundary-local refinement; no model or cache ownership."""
from dataclasses import dataclass
import math
from typing import Callable
import torch
from torch import Tensor, nn

Energy = Callable[[Tensor, Tensor, Tensor], Tensor]


@dataclass(frozen=True)
class Config:
    steps: int = 3
    tau: float = 0.5  # nats; calibrate on disjoint development data
    lr: float = 1.0
    lambda_prox: float = 0.1
    radius: float = 2.0
    backtracks: int = 5

    def __post_init__(self):
        if not isinstance(self.steps, int) or not isinstance(self.backtracks, int):
            raise ValueError("integer step counts required")
        if self.steps < 0 or self.backtracks < 0:
            raise ValueError("negative step count")
        if not all(math.isfinite(v) for v in (self.tau, self.lr, self.lambda_prox, self.radius)):
            raise ValueError("nonfinite configuration")
        if not 0 <= self.tau <= math.log(256) or min(self.lr, self.radius, self.lambda_prox) <= 0:
            raise ValueError("invalid refinement configuration")


def entropy(logits: Tensor) -> Tensor:
    lp = logits.float().log_softmax(-1)
    return -(lp.exp() * lp).sum(-1)


def margin_energy(h: Tensor, logits: Tensor, h0: Tensor) -> Tensor:
    """Label-free confidence sharpening; not an independent correctness signal."""
    top = logits.float().topk(2, dim=-1).values
    return torch.nn.functional.softplus(top[..., 1] - top[..., 0])


@torch.no_grad()
def refine(h: Tensor, readout: nn.Module, energy: Energy = margin_energy,
           config: Config = Config()) -> Tensor:
    """Return byte logits [B,256] from current boundary [B,D].

    readout must be frozen, eval-mode, deterministic and row-local; energy
    must be pure, row-local, differentiable, and use no future/target bytes.
    Readout parameters must be ordinary (not inference-created) tensors.
    No mutation of h, model, cache, RNG, or parameter gradients is performed.
    Call only after normal causal KV writes; never feed refined h into KV.
    Invalid energy/gradient rows retain the last valid state.
    """
    baseline = readout(h)
    if config.steps == 0:
        return baseline
    if h.ndim != 2 or baseline.shape != (h.shape[0], 256):
        raise ValueError("expected [B,D] hidden and [B,256] byte logits")
    if readout.training or any(p.requires_grad for p in readout.parameters()):
        raise ValueError("readout must already be frozen and in eval mode")
    active = torch.isfinite(baseline).all(-1) & (entropy(baseline) > config.tau)
    if not active.any():
        return baseline
    with torch.inference_mode(False), torch.enable_grad():
        # Clone only gated hidden rows; FP32 optimization, native readout dtype.
        anchor = h[active].detach().float().clone()
        current = anchor.clone()
        def objective(x):
            z = readout(x.to(h.dtype)).float()
            e = energy(x, z, anchor)
            if e.shape != (x.shape[0],):
                raise ValueError("energy must return one scalar per row")
            return e.float() + config.lambda_prox * (x-anchor).square().sum(-1)
        for _ in range(config.steps):
            x = current.detach().requires_grad_(True)
            old = objective(x)
            if not old.requires_grad:
                break
            # Nonfinite rows cannot contaminate other rows under the purity contract.
            g, = torch.autograd.grad(old, x, torch.isfinite(old).to(old.dtype), allow_unused=True)
            if g is None:
                break
            with torch.no_grad():
                valid = torch.isfinite(old) & torch.isfinite(g).all(-1)
                g = torch.where(valid[:, None], g, torch.zeros_like(g))
                accepted = torch.zeros_like(valid)
                for j in range(config.backtracks + 1):
                    delta = current - config.lr * (0.5 ** j) * g - anchor
                    norm = delta.norm(dim=-1, keepdim=True).clamp_min(1e-12)
                    candidate = anchor + delta * (config.radius / norm).clamp(max=1)
                    new = objective(candidate)
                    take = valid & ~accepted & torch.isfinite(new) & (new < old)
                    current = torch.where(take[:, None], candidate, current)
                    accepted |= take
                    if (accepted | ~valid).all():
                        break
                if not accepted.any():
                    break
        with torch.no_grad():
            result = readout(current.to(h.dtype))
            changed = (current != anchor).any(-1) & torch.isfinite(result).all(-1)
    out = baseline.clone()
    out[active] = torch.where(changed[:, None], result, baseline[active])
    return out
