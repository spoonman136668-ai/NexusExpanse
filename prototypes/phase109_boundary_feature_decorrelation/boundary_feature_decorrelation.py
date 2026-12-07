"""Training-only VICReg-style variance and covariance penalties."""
import math
import torch
import torch.nn.functional as F


def boundary_terms(h, eps=1e-4):
    """Centered sample covariance, normalized by N-1 (not correlation)."""
    if h.ndim != 2 or not h.is_floating_point() or h.shape[1] == 0:
        raise ValueError('expected floating [N,d], d > 0')
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError('invalid epsilon')
    with torch.autocast(device_type=h.device.type, enabled=False):
        x = h.float()
        if len(x) < 2:
            zero = x.sum() * 0.0
            return zero, zero
        z = x - x.mean(0)
        c = z.T @ z / (len(x)-1)
        v = F.relu(1 - (c.diagonal().clamp_min(0) + eps).sqrt()).mean()
        off = c - torch.diag_embed(c.diagonal())
        return v, off.square().sum() / x.shape[1]


def training_loss(ce, h=None, mask=None, *, coeff=0.0, w_var=1., w_cov=1., training=True):
    """Call after causal forward, never from inference. Mask observed bytes only."""
    if not training or coeff == 0.0:
        return ce
    if any(not math.isfinite(v) or v < 0 for v in (coeff, w_var, w_cov)):
        raise ValueError('invalid loss weights')
    if h is None:
        raise ValueError('missing activations')
    if mask is not None:
        if h.ndim != 3 or mask.dtype != torch.bool or mask.shape != h.shape[:2]:
            raise ValueError('expected [B,T,d] and boolean [B,T] mask')
        h = h[mask]
    v, c = boundary_terms(h)
    return ce + coeff * (w_var*v + w_cov*c)


@torch.no_grad()
def effective_rank(h):
    """Exponential Shannon entropy of centered singular values."""
    x = h.detach().float()
    if x.ndim != 2 or len(x) < 2 or x.shape[1] == 0:
        return 0.0
    s = torch.linalg.svdvals(x - x.mean(0))
    if s.sum() == 0:
        return 0.0
    p = s / s.sum()
    p = p[p > 0]
    return float((-p*p.log()).sum().exp())
