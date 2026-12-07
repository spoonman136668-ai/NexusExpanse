"""Detached Phase 97 value head; never registered in the base LM or its KV cache."""
from io import BytesIO
import hashlib

import torch
from torch import nn
import torch.nn.functional as F
from nexus_expanse.snapshot_quant import pack_weights, unpack_weights

SCHEMA = 'nexus-value-critic-v1'


class ValueCritic(nn.Module):
    def __init__(self, d_model=1024):
        super().__init__()
        if type(d_model) is not int or not 1 <= d_model <= 4096:
            raise ValueError('invalid critic width')
        self.d_model = d_model
        self.mlp = nn.Sequential(nn.Linear(d_model, 128), nn.ReLU(), nn.Linear(128, 1))
        self.register_buffer('temperature', torch.ones((), dtype=torch.float32))

    def forward(self, hidden):
        return self.mlp(hidden.detach().to(dtype=torch.float32)).squeeze(-1) / self.temperature

    def loss(self, hidden, labels, *, pairs=None):
        logits = self(hidden)
        labels = labels.to(device=logits.device, dtype=torch.float32)
        if labels.shape != logits.shape or not torch.isfinite(labels).all() or ((labels < 0) | (labels > 1)).any():
            raise ValueError('invalid critic labels')
        loss = F.binary_cross_entropy_with_logits(logits, labels)
        if pairs is not None:
            if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != torch.long:
                raise ValueError('pairs require [preferred, rejected] integer indices')
            if len(pairs):
                loss = loss + F.softplus(logits[pairs[:, 1]] - logits[pairs[:, 0]]).mean()
        return loss

    @torch.no_grad()
    def calibrate(self, hidden, labels):
        labels = labels.to(device=hidden.device, dtype=torch.float32)
        raw = self.mlp(hidden.detach().float()).squeeze(-1)
        if raw.shape != labels.shape or len(raw) < 2 or set(labels.tolist()) != {0.0, 1.0}:
            raise ValueError('calibration requires both binary labels')
        temperatures = torch.logspace(-1, 1, 81, device=raw.device)
        losses = F.binary_cross_entropy_with_logits(
            raw[None] / temperatures[:, None], labels.expand(81, -1), reduction='none').mean(-1)
        self.temperature.copy_(temperatures[losses.argmin()])
        return float(self.temperature)


@torch.inference_mode()
def best_of_n_select(critic, hidden, candidates):
    """One batched critic forward, stable first-candidate tie breaking."""
    if hidden.ndim != 2 or not len(hidden) or len(hidden) != len(candidates):
        raise ValueError('one hidden row per nonempty candidate is required')
    scores = critic(hidden)
    if not torch.isfinite(scores).all():
        raise ValueError('nonfinite critic score')
    index = int(scores.argmax())
    return candidates[index], index, scores.detach().cpu()


def pack_critic(critic, snapshot_sha256, *, quant='int8'):
    if quant not in ('fp32', 'int8') or len(snapshot_sha256) != 64:
        raise ValueError('invalid critic artifact metadata')
    state = {key: val.detach().cpu().clone() for key, val in critic.state_dict().items()}
    scales = None if quant == 'fp32' else pack_weights(critic, state, quant)
    stream = BytesIO()
    torch.save(dict(schema=SCHEMA, d_model=critic.d_model, snapshot_sha256=snapshot_sha256,
                    quant=quant, state=state, scales=scales), stream)
    return stream.getvalue()


def restore_critic(raw, snapshot_sha256):
    if not 1 <= len(raw) <= 4_000_000:
        raise ValueError('critic artifact byte limit')
    saved = torch.load(BytesIO(raw), map_location='cpu', weights_only=True)
    if saved.get('schema') != SCHEMA or saved.get('snapshot_sha256') != snapshot_sha256:
        raise ValueError('critic schema or snapshot binding mismatch')
    # Loading a head must not consume the LM sampling RNG.
    with torch.random.fork_rng(devices=[]):
        critic = ValueCritic(saved['d_model'])
    if saved['quant'] == 'int8':
        unpack_weights(critic, saved['state'], 'int8', saved['scales'])
    elif saved['quant'] != 'fp32':
        raise ValueError('invalid critic quantization')
    critic.load_state_dict(saved['state'])
    if any(not torch.isfinite(t).all() for t in critic.state_dict().values()) or not 0 < float(critic.temperature) <= 100:
        raise ValueError('invalid critic tensors')
    return critic.eval()


def load_critic(path, snapshot_sha256):
    with open(path, 'rb') as stream:
        raw = stream.read(4_000_001)
    return restore_critic(raw, snapshot_sha256)


def train_critic_only(model, snapshot, train_rows, calibration_rows, *, steps=100, seed=0):
    """Rows are (trace bytes, passed bool, domain); detached features only."""
    from nexus_expanse.concept_sae import collect_residuals
    from nexus_expanse.diagnostic_archive import backbone_of, context_of
    if type(steps) is not int or not 1 <= steps <= 2000:
        raise ValueError('critic steps must be in 1..2000')
    window = context_of(model)
    seen = set()
    for rows in (train_rows, calibration_rows):
        if not rows or {label for _, label, _ in rows} != {False, True}:
            raise ValueError('each partition requires pass and fail traces')
        total = sum(len(raw) for raw, _, _ in rows)
        if sum(len(raw) for raw, _, domain in rows if domain == 'math') > 0.15 * total:
            raise ValueError('math byte share exceeds 15%')
        windows = set()
        for raw, label, domain in rows:
            if type(raw) is not bytes or not 1 <= len(raw) <= window or type(label) is not bool:
                raise ValueError('invalid byte trace')
            keys = {raw[i:i+32] for i in range(max(1, len(raw)-31))}
            if keys & seen:
                raise ValueError('trace overlap across partitions')
            windows.update(keys)
        seen.update(windows)
    layer = len(backbone_of(model).layers) - 1

    def features(rows):
        with torch.inference_mode():
            x = torch.stack([collect_residuals(model, raw, (layer,), window)[layer][-1] for raw, _, _ in rows]).float()
        return x.clone(), torch.tensor([label for _, label, _ in rows], dtype=torch.float32)

    before = {name: p.detach().clone() for name, p in backbone_of(model).named_parameters()}
    x, y = features(train_rows)
    cx, cy = features(calibration_rows)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        critic = ValueCritic(x.shape[-1])
        optimizer = torch.optim.Adam(critic.parameters(), lr=1e-3)
        positive, negative = torch.where(y == 1)[0], torch.where(y == 0)[0]
        pairs = torch.cartesian_prod(positive, negative)
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            loss = critic.loss(x, y, pairs=pairs)
            loss.backward()
            optimizer.step()
    critic.calibrate(cx, cy)
    if any(not torch.equal(before[name], p) for name, p in backbone_of(model).named_parameters()):
        raise RuntimeError('base LM changed during critic training')
    return pack_critic(critic, hashlib.sha256(snapshot).hexdigest()), dict(
        train_rows=len(x), calibration_rows=len(cx), loss=float(loss.detach()),
        temperature=float(critic.temperature), donor_forward_calls=0, base_weight_max_diff=0.0,
        added_kv_bytes=0, critic_parameters=sum(p.numel() for p in critic.parameters()))
