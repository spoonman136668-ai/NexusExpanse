"""Offline TIES fusion. No model execution, no runtime adapters."""
import math
import torch


@torch.no_grad()
def trim(delta, keep):
    if not 0 < keep <= 1:
        raise ValueError('keep must be in (0, 1]')
    flat = delta.flatten()
    n = math.ceil(keep * flat.numel())
    indices = torch.argsort(flat.abs(), descending=True, stable=True)[:n]
    out = torch.zeros_like(flat)
    out[indices] = flat[indices]
    return out.reshape_as(delta)


@torch.no_grad()
def anchor_null(delta, covariance, rtol=1e-8):
    """Project [out,in] delta on numerical null of PSD input second moment."""
    c = covariance.to(device=delta.device, dtype=torch.float64)
    if delta.ndim != 2 or c.shape != (delta.shape[1], delta.shape[1]):
        raise ValueError('covariance shape mismatch')
    if not 0 <= rtol < 1 or not torch.isfinite(c).all() or not torch.allclose(c, c.T):
        raise ValueError('invalid covariance')
    values, vectors = torch.linalg.eigh((c + c.T) / 2)
    scale = values.abs().max()
    if values.min() < -1e-10 * scale:
        raise ValueError('covariance is not PSD')
    basis = vectors[:, values > rtol * scale]
    d = delta.double()
    return (d - (d @ basis) @ basis.T).to(delta.dtype)


@torch.no_grad()
def merge(base, specialists, *, keep=.25, alpha=1., weights=None, anchors=None,
          naive=False):
    """State dict in/out. Weighted disjoint mean; exact sign ties abstain."""
    if not specialists or not math.isfinite(alpha) or alpha < 0 or not 0 < keep <= 1:
        raise ValueError('invalid merge configuration')
    weights = [1.] * len(specialists) if weights is None else list(weights)
    if len(weights) != len(specialists) or any(not math.isfinite(w) or w < 0 for w in weights) or not math.isfinite(sum(weights)) or sum(weights) <= 0:
        raise ValueError('invalid weights')
    anchors = {} if anchors is None else anchors
    if set(anchors) - set(base) or any(set(s) != set(base) for s in specialists):
        raise ValueError('checkpoint keys mismatch')
    result = {}
    for key, b in base.items():
        parts = [s[key] for s in specialists]
        if any(p.shape != b.shape or p.dtype != b.dtype or p.device != b.device for p in parts):
            raise ValueError('checkpoint metadata mismatch: ' + key)
        if not b.is_floating_point():
            if key in anchors or any(not torch.equal(p, b) for p in parts):
                raise ValueError('nonfloating state differs: ' + key)
            result[key] = b.clone()
            continue
        if not all(torch.isfinite(p).all() for p in [b, *parts]):
            raise ValueError('nonfinite state: ' + key)
        if alpha == 0:
            result[key] = b.clone()
            continue
        ds = [(p.double() - b.double()) for p in parts]
        ds = torch.stack(ds if naive else [trim(d, keep) for d in ds])
        w = torch.tensor(weights, dtype=ds.dtype, device=b.device)
        w = (w / w.sum()).reshape((-1,) + (1,) * b.ndim)
        vote = (ds * w).sum(0)
        if naive:
            delta = vote
        else:
            agree = (ds.sign() == vote.sign()) & (ds != 0) & (vote != 0)
            denominator = (agree * w).sum(0)
            delta = (ds * agree * w).sum(0) / torch.where(denominator > 0, denominator, 1.)
        if key in anchors:
            delta = anchor_null(delta, anchors[key])
        merged = (b.double() + alpha * delta).to(b.dtype)
        if not torch.isfinite(merged).all():
            raise ValueError('nonfinite merged state: ' + key)
        result[key] = merged
    return result


@torch.no_grad()
def pack_int8(state):
    """Reference symmetric per-tensor codec; not the Nexus native codec."""
    packed = {}
    for name, value in state.items():
        if not value.is_floating_point() or not torch.isfinite(value).all():
            raise ValueError('expected finite floating weights')
        x = value.detach().double().cpu()
        scale = x.abs().max() / 127
        if scale == 0:
            scale = torch.ones_like(scale)
        packed[name] = ((x / scale).round().clamp(-127, 127).to(torch.int8), scale)
    return packed


def unpack_int8(packed):
    return {name: q.double() * s for name, (q, s) in packed.items()}
