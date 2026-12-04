"""Read-only causal telemetry on native next-byte decoding."""

from collections import deque
from contextlib import contextmanager
import math

import torch
import torch.nn.functional as F

from nexus_expanse.boundary_compute import BoundaryKVCache
from nexus_expanse.kv_cache import CausalKVCache

WINDOW = 12
SHORT_REPEATS = 4
SHORT_MAX_PERIOD = 8
PHRASE_REPEATS = 3
MAX_PERIOD = 64


class HiddenTap:
    """Read a native pre-normalization residual without replaying inference."""

    def __init__(self):
        self.rows = None
        self.model = None

    @contextmanager
    def attach(self, model):
        self.model = model
        stream = model.stream
        backbone = stream.model if isinstance(stream, (CausalKVCache, BoundaryKVCache)) else stream.backbone

        def capture(_module, args):
            rows = args[0].detach()
            if rows.ndim == 3:
                rows = rows[:, len(stream.history) - 1, :]
            self.rows = rows.reshape(-1, rows.shape[-1])

        hook = backbone.out_norm.register_forward_pre_hook(capture)
        try:
            yield self
        finally:
            hook.remove()
            self.model = None

    def current(self):
        if self.model.reader.pending is not None or self.rows is None:
            return None
        return self.rows[0]


def _effective_rank(rows):
    gram = rows @ rows.T
    energy = torch.linalg.eigvalsh(gram).clamp_min_(0.0)
    power = energy[energy > 0]
    if not len(power):
        return 0.0
    mass = power / power.sum()
    return float((-mass * mass.log()).sum().exp())


class DecodeMonitor:
    """Flag exact repeated suffixes or simultaneous hidden and entropy collapse."""

    def __init__(self, artifact=None):
        self.artifact = artifact
        self.raw = deque(maxlen=MAX_PERIOD * PHRASE_REPEATS)
        self.hidden = deque(maxlen=WINDOW)
        self.steps = 0
        self.hidden_steps = 0
        self.peak_rank = 0.0
        self.alerts = {}
        self.latest = {}
        self.min_entropy = None
        self.max_error = None

    def _period(self):
        raw = bytes(self.raw)
        for period in range(1, min(MAX_PERIOD, len(raw) // PHRASE_REPEATS) + 1):
            repeats = SHORT_REPEATS if period <= SHORT_MAX_PERIOD else PHRASE_REPEATS
            length = period * repeats
            if len(raw) >= length and raw[-length:] == raw[-period:] * repeats:
                return period
        return None

    @torch.inference_mode()
    def observe(self, byte, probabilities, hidden):
        self.steps += 1
        self.raw.append(byte)
        p = probabilities.detach().to(device="cpu", dtype=torch.float64)
        entropy = float(-torch.special.xlogy(p, p).sum() / math.log(2.0))
        self.min_entropy = entropy if self.min_entropy is None else min(entropy, self.min_entropy)
        cosine, rank, drop, probability = None, None, None, None
        if hidden is not None:
            self.hidden_steps += 1
            row = hidden.detach().to(device="cpu", dtype=torch.float64).clone()
            if self.hidden:
                cosine = float(F.cosine_similarity(row, self.hidden[-1], dim=0))
            self.hidden.append(row)
            if len(self.hidden) == WINDOW:
                rank = _effective_rank(F.normalize(torch.stack(tuple(self.hidden)), dim=1))
                self.peak_rank = max(self.peak_rank, rank)
                drop = 1.0 - rank / self.peak_rank if self.peak_rank else 0.0
            if self.artifact is not None:
                from nexus_expanse.monitor_probe import error_probability

                probability = float(error_probability(self.artifact, row))
                self.max_error = probability if self.max_error is None else max(self.max_error, probability)
        period = self._period()
        self.latest = dict(entropy_bits=entropy, hidden_cosine=cosine, effective_rank=rank,
                           effective_rank_drop=drop, repeat_period=period, error_probability=probability)
        if period is not None:
            self._alert("repeating_bytes")
        if (rank is not None and cosine is not None and cosine >= 0.995 and entropy <= 0.5
                and (rank <= 1.1 or drop >= 0.5)):
            self._alert("joint_hidden_entropy_collapse")
        if probability is not None and probability >= 0.5:
            self._alert("probe_high_error_risk")

    def _alert(self, kind):
        if kind not in self.alerts:
            self.alerts[kind] = dict(kind=kind, byte_offset=self.steps - 1, **self.latest)

    def report(self):
        return dict(flagged=bool(self.alerts), steps=self.steps, hidden_observations=self.hidden_steps,
                    window=WINDOW, minimum_entropy_bits=self.min_entropy, peak_effective_rank=self.peak_rank,
                    max_error_probability=self.max_error, latest=self.latest, alerts=list(self.alerts.values()))
