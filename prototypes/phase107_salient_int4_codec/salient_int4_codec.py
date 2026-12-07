"""Phase 107: deterministic CPU reference codec, not an optimized kernel."""
import math
import torch
import torch.nn.functional as F


@torch.no_grad()
def channel_salience(activations):
    """Mean absolute activation per last-dimension channel; calibration only."""
    x = activations.detach().to(device='cpu', dtype=torch.float64)
    if x.ndim < 1 or not x.numel() or not torch.isfinite(x).all():
        raise ValueError('invalid calibration activations')
    return x.reshape(-1, x.shape[-1]).abs().mean(0)


@torch.no_grad()
def pack(weight, salience=None, fraction=0.02, group_size=64, axis='input'):
    """Protect floor(fraction * channels) along ONE axis; stable ties by index.

    For output protection use pre-bias output activation salience. Input and
    output protection are alternative policies, not cumulative allocations.
    Groups are contiguous along the unprotected axis after removing channels.
    """
    if axis not in ('input', 'output') or group_size not in (64, 128):
        raise ValueError('invalid axis or group size')
    if not math.isfinite(fraction) or not 0 <= fraction < 1:
        raise ValueError('invalid fraction')
    if weight.ndim != 2 or not weight.numel() or not weight.is_floating_point():
        raise ValueError('expected nonempty floating matrix')
    w = weight.detach().to(device='cpu', dtype=torch.float32)
    if not torch.isfinite(w).all() or w.abs().max() > 65504:
        raise ValueError('weights must be finite and FP16 representable in range')
    rows, cols = w.shape
    m = w if axis == 'input' else w.T
    n, c = m.shape
    k = math.floor(fraction * c)
    if k:
        if salience is None:
            raise ValueError('calibration salience required')
        s = salience.detach().to(device='cpu', dtype=torch.float64)
        if s.shape != (c,) or not torch.isfinite(s).all() or (s < 0).any():
            raise ValueError('invalid salience')
        idx = torch.argsort(s, descending=True, stable=True)[:k].sort().values
    else:
        idx = torch.empty(0, dtype=torch.long)
    keep = torch.ones(c, dtype=torch.bool)
    keep[idx] = False
    values = m[:, keep]
    groups = (c-k+group_size-1)//group_size
    padded = F.pad(values, (0, groups*group_size-(c-k))).reshape(n, groups, group_size)
    # Quantize using the STORED scale, including half rounding and underflow.
    scale = (padded.abs().amax(-1)/7).clamp_min(2**-24).half()
    q = (padded/scale.float().unsqueeze(-1)).round().clamp(-7, 7).to(torch.int16)+8
    packed = (q[..., 0::2] | (q[..., 1::2] << 4)).to(torch.uint8)
    return {'header': torch.tensor([1, rows, cols, group_size, int(axis == 'output')], dtype=torch.int64),
            'indices': idx.to(torch.int32), 'scales': scale.contiguous(),
            'packed': packed.contiguous(), 'salient': m[:, idx].half().contiguous()}


def payload_bytes(state):
    """All tensor bytes (metadata included); excludes torch.save container overhead."""
    return sum(t.numel()*t.element_size() for t in state.values())


@torch.no_grad()
def unpack(state):
    """Decode into FP32 on CPU. No trainable parameters or KV state are created."""
    if set(state) != {'header', 'indices', 'scales', 'packed', 'salient'}:
        raise ValueError('invalid state fields')
    h, idx, scale, packed, salient = (state[k] for k in ('header', 'indices', 'scales', 'packed', 'salient'))
    if h.dtype != torch.int64 or h.shape != (5,):
        raise ValueError('invalid header')
    version, rows, cols, g, axis = h.tolist()
    if version != 1 or min(rows, cols) <= 0 or g not in (64, 128) or axis not in (0, 1):
        raise ValueError('unsupported header')
    n, c = (rows, cols) if axis == 0 else (cols, rows)
    k = idx.numel()
    if idx.dtype != torch.int32 or idx.ndim != 1 or k >= c or (idx < 0).any() or (idx >= c).any() or (idx[1:] <= idx[:-1]).any():
        raise ValueError('invalid indices')
    groups = (c-k+g-1)//g
    if scale.dtype != torch.float16 or scale.shape != (n, groups) or not torch.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError('invalid scales')
    if packed.dtype != torch.uint8 or packed.shape != (n, groups, g//2):
        raise ValueError('invalid packed shape')
    if salient.dtype != torch.float16 or salient.shape != (n, k) or not torch.isfinite(salient).all():
        raise ValueError('invalid salient values')
    lo, hi = packed & 15, packed >> 4
    if (lo == 0).any() or (hi == 0).any():
        raise ValueError('invalid symmetric INT4 code')
    q = torch.stack((lo, hi), -1).reshape(n, groups, g).float()-8
    values = (q*scale.float().unsqueeze(-1)).reshape(n, -1)[:, :c-k]
    keep = torch.ones(c, dtype=torch.bool)
    keep[idx.long()] = False
    m = torch.empty((n, c), dtype=torch.float32)
    m[:, keep], m[:, idx.long()] = values, salient.float()
    return (m if axis == 0 else m.T).contiguous()


def linear(x, state, bias=None):
    """Reference dequantized matmul; temporary dense weight, not fused INT4."""
    w = unpack(state).to(device=x.device, dtype=x.dtype)
    return F.linear(x, w, bias)
