"""Training-only raw-byte objective; no model hooks or state."""
import math
import torch
import torch.nn.functional as F


def zloss_focal_byte_loss(logits, targets, z_coeff=1e-4, focal_gamma=0.5,
                          ignore_index=-100):
    """Mean over valid bytes. Caller aligns next-byte targets (no shifting here).

    Shapes [..., 256] and [...]; targets are int64 byte IDs or ignore_index.
    Both coefficients zero dispatches native CE, including its empty-mask behavior.
    Active loss rejects an empty valid set. FP32 arithmetic cannot rescue nonfinite
    inputs or values outside the representable FP32 range.
    """
    if logits.ndim < 2 or logits.shape[-1] != 256 or logits.shape[:-1] != targets.shape:
        raise ValueError('expected logits [...,256] and targets [...]')
    if targets.dtype != torch.long or not logits.is_floating_point():
        raise TypeError('expected floating logits and int64 targets')
    if any(not math.isfinite(x) or x < 0 for x in (z_coeff, focal_gamma)):
        raise ValueError('coefficients must be finite and nonnegative')
    if 0 <= ignore_index <= 255:
        raise ValueError('ignore_index must not hide a valid byte')
    flat = logits.reshape(-1, 256)
    labels = targets.reshape(-1)
    if z_coeff == 0.0 and focal_gamma == 0.0:
        return F.cross_entropy(flat, labels, ignore_index=ignore_index)
    valid = labels != ignore_index
    if not valid.any():
        raise ValueError('active objective needs at least one valid byte')
    with torch.autocast(device_type=logits.device.type, enabled=False):
        x = flat[valid].float()
        y = labels[valid]
        ce = F.cross_entropy(x, y, reduction='none')
        if focal_gamma != 0.0:
            # 1-exp(-CE), computed accurately even for confident predictions.
            weight = (-torch.expm1(-ce.detach())).clamp(0, 1).pow(focal_gamma)
            ce = ce * weight
        loss = ce.mean()
        if z_coeff != 0.0:
            loss = loss + z_coeff * torch.logsumexp(x, dim=-1).square().mean()
        return loss
