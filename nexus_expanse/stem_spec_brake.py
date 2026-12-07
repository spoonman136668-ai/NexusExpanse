"""Opt-in Phase 93/94 candidate for the Phase 71 boundary cache.

Reference verification uses the native one-byte kernels. Parallel upper
verification is experimental: different GEMM/SDPA geometries can round
differently and must not be advertised as bit-exact without qualification.
"""
from collections import deque
import math

import torch
from torch import nn
from torch.nn import functional as F

from nexus_expanse.boundary_compute import BoundaryKVCache, STRUCTURAL


class StemHead(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.draft = nn.Linear(width, 256)
        self.brake = nn.Sequential(nn.Linear(4, 16), nn.SiLU(), nn.Linear(16, 1))
        # Calibration state is not a trainable parameter or a KV allocation.
        self.register_buffer("cal_kind", torch.zeros((), dtype=torch.int64))
        self.register_buffer("cal_affine", torch.tensor([1., 0.]))
        self.register_buffer("cal_iso", torch.linspace(0., 1., 64))
        self.register_buffer("calibrated", torch.tensor(False))

    def forward(self, lower):
        return self.draft(lower.detach().to(self.draft.weight.dtype)).float()

    @staticmethod
    def features(stem, final, residual_rms):
        p = stem.detach().float().softmax(-1)
        q = final.detach().float().softmax(-1)
        m = (p + q) * .5
        tiny = torch.finfo(p.dtype).tiny
        def kl(a, b):
            return (a * (a.clamp_min(tiny).log() - b.clamp_min(tiny).log())).sum(-1)
        top = q.topk(2, dim=-1).values
        return torch.stack(((kl(p, m) + kl(q, m)) * .5, top[..., 0] - top[..., 1],
                            -(q * q.clamp_min(tiny).log()).sum(-1),
                            residual_rms.detach().float()), -1)

    def error_logits(self, stem, final, residual_rms):
        f = self.features(stem, final, residual_rms)
        return self.brake(f.to(self.brake[0].weight.dtype)).squeeze(-1).float()

    def error_probability(self, score):
        kind = int(self.cal_kind)
        if kind == 2:
            index = (score.float().sigmoid() * 64).long().clamp(0, 63)
            return self.cal_iso.float()[index]
        return (score.float() * self.cal_affine[0].float() + self.cal_affine[1].float()).sigmoid()

    def decision(self, stem, final, residual_rms, threshold=.5):
        if not 0 < threshold < 1 or not bool(self.calibrated):
            raise ValueError("brake requires held-out calibration and a threshold in (0,1)")
        p = float(self.error_probability(self.error_logits(stem, final, residual_rms)))
        return {"p_err": p, "action": "ABSTAIN_OR_RETRIEVE" if p >= threshold else "CONTINUE"}


def fit_calibration(head, scores, labels, method="platt"):
    """Fit only on a separate calibration split, never on evaluation labels."""
    x = scores.detach().float().cpu().flatten()
    y = labels.detach().float().cpu().flatten()
    if (x.shape != y.shape or not x.numel() or not torch.isfinite(x).all()
            or not ((y == 0) | (y == 1)).all() or y.min() == y.max()):
        raise ValueError("calibration requires finite scores and both binary outcomes")
    if method in ("platt", "temperature"):
        a = torch.zeros((), requires_grad=True)
        b = torch.zeros((), requires_grad=method == "platt")
        opt = torch.optim.LBFGS([a, b] if b.requires_grad else [a], max_iter=50,
                                line_search_fn="strong_wolfe")
        def closure():
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(x * a.clamp(-8, 8).exp() + b, y)
            loss = loss + 1e-6 * (a.square() + b.square())
            loss.backward()
            return loss
        opt.step(closure)
        with torch.no_grad():
            head.cal_affine.copy_(torch.stack((a.clamp(-8, 8).exp(), b)))
            head.cal_kind.fill_(1)
    elif method == "isotonic":
        bins = (x.sigmoid() * 64).long().clamp(0, 63)
        counts = torch.bincount(bins, minlength=64)
        totals = torch.bincount(bins, weights=y, minlength=64)
        blocks = []
        for i in range(64):
            if counts[i]:
                blocks.append([i, i, float(totals[i]), int(counts[i])])
                while len(blocks) > 1 and blocks[-2][2] / blocks[-2][3] > blocks[-1][2] / blocks[-1][3]:
                    r = blocks.pop()
                    l = blocks.pop()
                    blocks.append([l[0], r[1], l[2] + r[2], l[3] + r[3]])
        values = torch.empty(64)
        for i, block in enumerate(blocks):
            start = 0 if i == 0 else block[0]
            end = blocks[i + 1][0] if i + 1 < len(blocks) else 64
            values[start:end] = block[2] / block[3]
        with torch.no_grad():
            head.cal_iso.copy_(values)
            head.cal_kind.fill_(2)
    else:
        raise ValueError("unknown calibration method")
    head.calibrated.fill_(True)


def attach_head(model):
    if model.boundary_gate is None or not model.lower_dim or model.boundary_upper_start <= 0:
        raise ValueError("stem head requires a narrow boundary stem")
    if getattr(model, "stem_head", None) is None:
        with torch.random.fork_rng(devices=[]):
            head = StemHead(model.lower_dim)
        model.stem_head = head.to(device=model.emb.weight.device, dtype=model.emb.weight.dtype)
    return model.stem_head


def freeze_for_head(model):
    head = attach_head(model)
    model.eval().requires_grad_(False)
    for param in model.parameters():
        param.grad = None
    head.requires_grad_(True)
    return head


def _lower(cache, byte):
    m = cache.model
    slot = cache.position % cache.limit
    lower = (m.emb.weight[byte] + m.pos_emb.weight[slot])[None]
    for i in range(m.boundary_upper_start):
        lower = cache._layer(i, m.layers[i], lower, slot)
    return lower


def _upper(cache, byte, lower):
    m = cache.model
    pos = cache.position
    if cache.boundary_positions and pos - cache.boundary_positions[0] >= cache.limit:
        cache.boundary_positions.popleft()
        for i in range(m.boundary_upper_start, len(m.layers)):
            k, v = cache.kv[i]
            cache.kv[i] = (k[:, :, 1:].clone(), v[:, :, 1:].clone())
    if pos == 0 or byte in STRUCTURAL or pos - cache.last_boundary == m.boundary_stride_cap:
        upper = lower if m.boundary_up_proj is None else m.boundary_up_proj(lower)
        for i in range(m.boundary_upper_start, len(m.layers)):
            upper = cache._layer(i, m.layers[i], upper, pos % cache.limit)
        cache.upper_hidden = upper if m.boundary_down_proj is None else m.boundary_down_proj(upper)
        cache.last_boundary = pos
        cache.boundary_positions.append(pos)
    return _readout(cache, lower)


def _readout(cache, lower):
    m = cache.model
    residual = m.boundary_gate.tanh() * cache.upper_hidden
    final = F.linear(m.out_norm(lower + residual), m.readout_weight)[0]
    return final, residual.float().square().mean().sqrt()


@torch.no_grad()
def observe(cache, byte):
    if not isinstance(cache, BoundaryKVCache) or cache.probe is not None:
        raise ValueError("Phase 93/94 requires an unintervened BoundaryKVCache")
    if type(byte) is not int or not 0 <= byte <= 255:
        raise ValueError("expected raw byte")
    lower = _lower(cache, byte)
    final, rms = _upper(cache, byte, lower)
    cache.position += 1
    return lower[0], final, rms


def _upper_state(cache):
    cut = cache.model.boundary_upper_start
    return (cache.last_boundary, tuple(cache.boundary_positions), cache.upper_hidden,
            tuple(cache.kv[cut:]))


def _restore_upper(cache, state):
    cache.last_boundary, positions, cache.upper_hidden, kv = state
    cache.boundary_positions = deque(positions)
    cache.kv[cache.model.boundary_upper_start:] = kv


def _parallel_upper(cache, draft, lowers, start):
    """One compact upper pass, only before rolling eviction; candidate numerics."""
    m = cache.model
    cut = m.boundary_upper_start
    last = cache.last_boundary
    indices = []
    for j, byte in enumerate(draft):
        if byte in STRUCTURAL or start + j - last == m.boundary_stride_cap:
            indices.append(j)
            last = start + j
    original = _upper_state(cache)
    old = len(cache.boundary_positions)
    upper = None
    if indices:
        upper = torch.cat([lowers[j] for j in indices], 0)
        if m.boundary_up_proj is not None:
            upper = m.boundary_up_proj(upper)
        n = len(indices)
        for i in range(cut, len(m.layers)):
            layer = m.layers[i]
            a = layer.attn
            packed = F.linear(layer.attn_norm(upper), a.in_proj_weight, a.in_proj_bias)
            q, k, v = (part.reshape(n, a.num_heads, a.head_dim).transpose(0, 1)[None]
                       for part in packed.chunk(3, -1))
            keys, values = cache.kv[i]
            keys, values = torch.cat((keys, k), 2), torch.cat((values, v), 2)
            mask = torch.arange(old + n, device=q.device)[None, :] <= (
                old + torch.arange(n, device=q.device)[:, None])
            attended = F.scaled_dot_product_attention(q, keys, values, attn_mask=mask)
            upper = upper + a.out_proj(attended[0].transpose(0, 1).reshape(n, -1))
            normalized = layer.ffn_norm(upper)
            ffn = layer.ffn
            delta = ffn.fc2(F.silu(ffn.fc1(normalized)))
            if ffn.enable_skip:
                delta = torch.where((ffn.gate_scores(normalized) >= ffn.tau_eval).reshape(n, 1), delta, 0.)
            upper = upper + delta
            cache.kv[i] = (keys, values)
        if m.boundary_down_proj is not None:
            upper = m.boundary_down_proj(upper)
    final_kv = tuple(cache.kv[cut:])
    states, rows = [original], []
    rank = 0
    for j, lower in enumerate(lowers):
        if rank < len(indices) and indices[rank] == j:
            cache.upper_hidden = upper[rank:rank + 1]
            cache.last_boundary = start + j
            cache.boundary_positions.append(start + j)
            rank += 1
        cache.kv[cut:] = [(k[:, :, :old + rank], v[:, :, :old + rank]) for k, v in final_kv]
        rows.append((lower[0], *_readout(cache, lower)))
        states.append(_upper_state(cache))
    return rows, states


def distribution(logits, temperature, top_p):
    if not math.isfinite(temperature) or temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("invalid sampling settings")
    if temperature == 0:
        p = torch.zeros_like(logits, dtype=torch.float64)
        p[logits.argmax()] = 1.
        return p.cpu()
    # Match the native reader (device-side FP64 softmax) and nucleus_byte.
    logs = logits.detach().double().softmax(0).cpu().log()
    p = ((logs - logs.max()) / temperature).softmax(0)
    ordered, ids = p.sort(descending=True, stable=True)
    keep = ordered.cumsum(0) - ordered < top_p
    result = torch.zeros_like(p)
    result[ids] = ordered * keep
    return result / result.sum()


def _sample(p, rng):
    return int(torch.multinomial(p, 1, generator=rng))


@torch.no_grad()
def decode(cache, prompt, length, *, k=0, temperature=0., top_p=1., seed=42,
           parallel=False, brake=False, threshold=.5, on_brake=None):
    """Fresh neural-only stream; no episodic/adaptive/repetition/engram mixing.

    Parallel verification is explicitly experimental and greedy-only. Exact
    reference mode uses the same scalar kernel geometry as ordinary decoding.
    The hook observes decisions and can stop generation; it never invokes tools.
    """
    if not prompt or length < 1 or k not in (0, 4, 5, 6):
        raise ValueError("expected prompt, positive length and k in {0,4,5,6}")
    if parallel and (not k or temperature != 0):
        raise ValueError("experimental parallel verification is greedy-only")
    head = getattr(cache.model, "stem_head", None)
    if (k or brake) and head is None:
        raise ValueError("load a trained stem-head snapshot")
    if brake and parallel:
        raise ValueError("brake requires exact reference verification")
    cache.reset()
    for byte in prompt:
        current = observe(cache, byte)
    rng = torch.Generator().manual_seed(seed)
    output, decisions = bytearray(), []
    proposed = accepted = parallel_blocks = 0
    def should_stop(row):
        if not brake:
            return False
        lower, final, rms = row
        decision = head.decision(head(lower), final, rms, threshold)
        decisions.append(decision)
        if decision["action"] != "ABSTAIN_OR_RETRIEVE":
            return False
        if on_brake is not None:
            on_brake(decision, bytes(prompt) + bytes(output))
        return True

    while len(output) < length:
        lower, final, rms = current
        if should_stop(current):
            break
        p = distribution(final, temperature, top_p)
        n = min(k, cache.limit, length - len(output))
        if not n:
            byte = int(p.argmax()) if temperature == 0 else _sample(p, rng)
            output.append(byte)
            current = observe(cache, byte)
            continue
        start = cache.position
        old_upper = _upper_state(cache)
        backup, drafts, lowers, qs = [], [], [], []
        for j in range(n):
            q = distribution(head(lower), temperature, top_p)
            byte = int(q.argmax()) if temperature == 0 else _sample(q, rng)
            cache.position = start + j
            slot = cache.position % cache.limit
            backup.append([(key[:, :, slot:slot + 1].clone(), value[:, :, slot:slot + 1].clone())
                           for key, value in cache.kv[:cache.model.boundary_upper_start]]
                          if cache.position >= cache.limit else None)
            lower = _lower(cache, byte)[0]
            drafts.append(byte)
            lowers.append(lower[None])
            qs.append(q)
        proposed += n
        cache.position = start
        if parallel and start + n <= cache.limit:
            rows, states = _parallel_upper(cache, drafts, lowers, start)
            parallel_blocks += 1
        else:
            rows, states = [], [old_upper]
            for j, (byte, hidden) in enumerate(zip(drafts, lowers, strict=True)):
                cache.position = start + j
                rows.append((hidden[0], *_upper(cache, byte, hidden)))
                states.append(_upper_state(cache))
        keep = 0
        replacement = None
        stopped = False
        for j, byte in enumerate(drafts):
            if j and should_stop(rows[j - 1]):
                stopped = True
                break
            target = distribution((current if j == 0 else rows[j - 1])[1], temperature, top_p)
            q = qs[j]
            if temperature == 0:
                ok = byte == int(target.argmax())
            else:
                ok = float(torch.rand((), generator=rng, dtype=torch.float64)) < min(1., float(target[byte] / q[byte]))
            if not ok:
                if temperature == 0:
                    replacement = int(target.argmax())
                else:
                    residual = (target - q).clamp_min(0)
                    if not float(residual.sum()) > 0:
                        raise RuntimeError("empty rejection residual")
                    replacement = _sample(residual / residual.sum(), rng)
                break
            output.append(byte)
            keep += 1
        accepted += keep
        # Restore overwritten ring slots belonging only to the rejected suffix.
        for j in range(n - 1, keep - 1, -1):
            if backup[j] is not None:
                slot = (start + j) % cache.limit
                for (key, value), (old_k, old_v) in zip(cache.kv, backup[j]):
                    key[:, :, slot:slot + 1].copy_(old_k)
                    value[:, :, slot:slot + 1].copy_(old_v)
        _restore_upper(cache, states[keep])
        cache.position = start + keep
        if keep:
            current = rows[keep - 1]
        if parallel:
            cut = cache.model.boundary_upper_start
            cache.kv[cut:] = [(key.clone(), value.clone()) for key, value in cache.kv[cut:]]
            cache.upper_hidden = cache.upper_hidden.clone()
        if stopped:
            break
        if len(output) < length:
            if replacement is None:
                if should_stop(current):
                    break
                target = distribution(current[1], temperature, top_p)
                replacement = int(target.argmax()) if temperature == 0 else _sample(target, rng)
            output.append(replacement)
            current = observe(cache, replacement)
    return bytes(output), {"drafted": proposed, "accepted": accepted,
                           "parallel_blocks": parallel_blocks, "brake": decisions,
                           "acceptance_rate": accepted / proposed if proposed else None}
