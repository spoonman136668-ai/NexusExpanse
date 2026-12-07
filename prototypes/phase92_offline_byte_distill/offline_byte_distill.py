"""Phase 92 standalone reference prototype. No teacher/model loader or inference hooks.

All probabilities passed here are already computed offline. Token IDs are integer
indices into exact decoded byte strings (not tokenizer display strings).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import tempfile
from dataclasses import dataclass
from collections import defaultdict
from typing import Mapping, Sequence

import torch
from torch import nn
from torch.nn import functional as F

V = 256
STOP = 256
FORMAT = 'phase92-byte-cache-v1'
MATH_CAP = 0.15


def _distribution(values, size):
    p = torch.as_tensor(values, dtype=torch.float64, device='cpu').detach()
    if p.shape != (size,) or not torch.isfinite(p).all() or (p < 0).any():
        raise ValueError('invalid probability distribution')
    total = float(p.sum())
    if not math.isclose(total, 1., abs_tol=1e-6, rel_tol=0):
        raise ValueError('distribution must sum to one')
    return p / total


class _Node:
    def __init__(self):
        self.children = {}
        self.ids = []


class BPEByteTrie:
    """Exact distribution for one token draw, or a byte stream of token draws.

    Empty/special tokens are deliberately unsupported. Handle them explicitly in
    an offline exporter; never silently drop their mass or decode replacement text.
    """
    def __init__(self, vocabulary: Sequence[bytes]):
        self.vocabulary = tuple(vocabulary)
        if not self.vocabulary or any(not isinstance(b, bytes) or not b for b in self.vocabulary):
            raise ValueError('vocabulary must contain nonempty exact byte strings')
        self.root = _Node()
        for i, token in enumerate(self.vocabulary):
            n = self.root
            for b in token:
                n = n.children.setdefault(b, _Node())
            n.ids.append(i)

    def _masses(self, p):
        mass = {}
        terminal = {}
        def visit(n):
            terminal[n] = math.fsum(float(p[i]) for i in n.ids)
            mass[n] = math.fsum([terminal[n], *(visit(c) for c in n.children.values())])
            return mass[n]
        visit(self.root)
        return mass, terminal

    def token_events(self, probabilities, token_id: int) -> torch.Tensor:
        """[length+1,257] rows; final event STOP (or alias selection separately).

        Product including STOP equals total probability of the decoded byte string.
        Duplicate byte strings require an additional token-ID selection factor.
        """
        if not 0 <= token_id < len(self.vocabulary):
            raise ValueError('invalid token ID')
        p = _distribution(probabilities, len(self.vocabulary))
        if p[token_id] <= 0:
            raise ValueError('cannot condition on a zero-probability token')
        mass, terminal = self._masses(p)
        n = self.root
        rows = []
        for b in (*self.vocabulary[token_id], STOP):
            r = torch.zeros(V + 1, dtype=torch.float64)
            for k, c in n.children.items():
                r[k] = mass[c] / mass[n]
            r[STOP] = terminal[n] / mass[n]
            rows.append(r)
            if b != STOP:
                n = n.children[b]
        return torch.stack(rows)

    def token_likelihood(self, probabilities, token_id):
        p = _distribution(probabilities, len(self.vocabulary))
        rows = self.token_events(p, token_id)
        token = self.vocabulary[token_id]
        string_mass = math.fsum(float(p[i]) for i, b in enumerate(self.vocabulary) if b == token)
        return float(rows[:-1, :][torch.arange(len(token)), list(token)].prod() * rows[-1, STOP]) * float(p[token_id]) / string_mass

    def strict_byte_rows(self, probabilities, token_id) -> torch.Tensor:
        """Original 256-way chain identity, ONLY when it is mathematically valid."""
        rows = self.token_events(probabilities, token_id)
        p = _distribution(probabilities, len(self.vocabulary))
        token = self.vocabulary[token_id]
        aliases = sum(1 for i, b in enumerate(self.vocabulary) if b == token and p[i] > 0)
        if (rows[:-1, STOP] != 0).any() or (rows[-1, :V] != 0).any() or aliases != 1:
            raise ValueError('ambiguous token boundary/alias; use stream marginalization')
        return rows[:-1, :V]

    def stream_rows(self, observed: bytes, distributions: Mapping[tuple[int, ...], Sequence[float]],
                    *, max_states=4096) -> torch.Tensor:
        """Exact causal byte rows from PRECOMPUTED token-history distributions.

        Start at a known document boundary. State=(selected token history,
        unconsumed bytes of last selected token). At each byte, marginalize ALL
        compatible histories, including token boundaries. Missing distributions or
        state overflow abort; no beam pruning, target-token selection, or teacher calls.
        Rows are emitted BEFORE consuming the observed byte. Exponential worst case.
        """
        if max_states < 1 or not isinstance(observed, bytes):
            raise ValueError('invalid stream or state cap')
        states = {((), b''): 1.0}
        rows = []
        for actual in observed:
            row = torch.zeros(V, dtype=torch.float64)
            nxt = defaultdict(float)
            expanded = 0
            for (history, pending), weight in states.items():
                if pending:
                    options = ((history, pending, weight),)
                else:
                    if history not in distributions:
                        raise ValueError(f'missing offline distribution for history {history}')
                    p = _distribution(distributions[history], len(self.vocabulary))
                    options = ((history + (i,), token, weight * float(p[i]))
                               for i, token in enumerate(self.vocabulary) if p[i] > 0)
                for h, b, w in options:
                    expanded += 1
                    if expanded > max_states:
                        raise ValueError('exact marginalization state cap exceeded')
                    row[b[0]] += w
                    if b[0] == actual and w > 0:
                        nxt[(h, b[1:])] += w
            total = float(row.sum())
            evidence = float(row[actual])
            if not math.isclose(total, 1., abs_tol=1e-10) or evidence <= 0:
                raise ValueError('invalid state mass or impossible observed prefix')
            rows.append(row / total)
            states = {s: w / evidence for s, w in nxt.items()}
        return torch.stack(rows) if rows else torch.empty((0, V), dtype=torch.float64)


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def _windows(data):
    return (data[i:i+32] for i in range(max(0, len(data)-31)))


def _json(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False)+'\n').encode()


def _record(k):
    return struct.Struct('<' + 'B'*k + 'e'*k + 'f')


@dataclass(frozen=True)
class CachedByteBatch:
    ids: torch.Tensor
    probabilities: torch.Tensor
    tail_mass: torch.Tensor
    temperature: float

    def to(self, device):
        return CachedByteBatch(self.ids.to(device), self.probabilities.to(device),
                               self.tail_mass.to(device), self.temperature)


class OfflineByteDistillWriter:
    """Atomic new-directory publication; one record per next-byte target.

    Caller supplies document bytes and already-causal rows aligned to those bytes.
    Math share = math-domain bytes / all cached bytes. Document boundaries must
    reset the model context; cross-document concatenation is also overlap-checked.
    Provenance strings are declarations, not authentication or causal certification.
    """
    def __init__(self, path, *, k=8, temperature=1., heldout_streams: Sequence[bytes],
                 provenance: Mapping[str, str]):
        if k not in (8, 16) or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('invalid cache K or temperature')
        if not heldout_streams or any(not isinstance(s, bytes) or not s for s in heldout_streams):
            raise ValueError('nonempty held-out streams required')
        required = {'teacher_revision', 'vocabulary_sha256', 'export_protocol'}
        if not required.issubset(provenance) or any(not isinstance(v, str) or not v for v in provenance.values()):
            raise ValueError('missing provenance')
        if len(provenance['vocabulary_sha256']) != 64 or any(c not in '0123456789abcdef' for c in provenance['vocabulary_sha256']):
            raise ValueError('invalid vocabulary digest')
        self.path = Path(path)
        if self.path.exists():
            raise FileExistsError(self.path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.k, self.temperature = k, float(temperature)
        self.provenance = dict(provenance)
        self.heldout_hashes = [_sha(s) for s in heldout_streams]
        self.heldout = set(_windows(b''.join(heldout_streams)))
        self.temp = Path(tempfile.mkdtemp(prefix='.phase92-', dir=self.path.parent))
        self.file = open(self.temp / 'records.bin', 'wb')
        self.docs = []
        self.count = self.math_count = 0
        self.suffix = b''
        self.failed = False
        self.closed = False

    def __enter__(self):
        return self

    def __exit__(self, kind, value, tb):
        if kind is None:
            self.finish()
        else:
            self.abort()

    def abort(self):
        if not self.closed:
            self.file.close()
            shutil.rmtree(self.temp, ignore_errors=True)
            self.closed = True

    def add_document(self, data: bytes, rows, *, domain: str):
        if self.closed or self.failed:
            raise ValueError('writer not usable')
        try:
            if not isinstance(data, bytes) or not data or domain not in ('math','text','code','other'):
                raise ValueError('invalid document/domain')
            p = torch.as_tensor(rows, dtype=torch.float64, device='cpu').detach()
            if p.shape != (len(data), V):
                raise ValueError('one distribution required per byte')
            if any(w in self.heldout for w in _windows(self.suffix + data)):
                raise ValueError('held-out 32-byte overlap')
            rec = _record(self.k)
            for actual, row in zip(data, p):
                row = _distribution(row, V)
                if row[actual] <= 0:
                    raise ValueError('observed byte has zero teacher probability')
                order = torch.argsort(row, descending=True, stable=True)
                ids = order[:self.k]
                vals = row[ids]
                tail = float(row[order[self.k:]].sum())
                # FP16 top probabilities, FP32 original tail; reader restores top mass.
                packed = rec.pack(*ids.tolist(), *vals.tolist(), tail)
                self.file.write(packed)
            self.docs.append({'offset': self.count, 'length': len(data), 'sha256': _sha(data), 'domain': domain})
            self.count += len(data)
            self.math_count += len(data) if domain == 'math' else 0
            self.suffix = (self.suffix + data)[-31:]
        except BaseException:
            self.failed = True
            raise

    def finish(self):
        if self.closed:
            raise ValueError('writer closed')
        try:
            if self.failed or not self.count or self.math_count * 100 > self.count * 15:
                raise ValueError('failed/empty cache or math share exceeds 15%')
            self.file.flush()
            os.fsync(self.file.fileno())
            self.file.close()
            manifest = {'format': FORMAT, 'k': self.k, 'temperature': self.temperature,
                        'record_bytes': _record(self.k).size, 'count': self.count,
                        'math_bytes': self.math_count, 'math_share': self.math_count / self.count,
                        'overlap_window': 32, 'overlap_count': 0,
                        'heldout_sha256': self.heldout_hashes, 'documents': self.docs,
                        'provenance': self.provenance, 'records_sha256': _file_sha(self.temp/'records.bin')}
            raw = _json(manifest)
            (self.temp/'manifest.json').write_bytes(raw)
            (self.temp/'manifest.sha256').write_text(_sha(raw)+'\n', encoding='ascii')
            if self.path.exists():
                raise FileExistsError(self.path)
            self.temp.rename(self.path)
            self.closed = True
            return _sha(raw)
        except BaseException:
            self.abort()
            raise


class OfflineByteDistillReader:
    """Verifies custody and aligns reads to caller-supplied exact document bytes.

    Cache directory must be immutable during use. Pin manifest digest externally
    for trust; a co-located hash alone only detects accidental corruption.
    """
    def __init__(self, path, *, expected_manifest_sha256: str):
        self.path = Path(path)
        raw = (self.path/'manifest.json').read_bytes()
        digest = _sha(raw)
        if digest != expected_manifest_sha256 or digest != (self.path/'manifest.sha256').read_text().strip():
            raise ValueError('manifest digest mismatch')
        m = json.loads(raw)
        self.manifest = m
        if m['format'] != FORMAT or m['k'] not in (8, 16) or not math.isfinite(m['temperature']) or m['temperature'] <= 0:
            raise ValueError('unsupported manifest')
        self.k, self.temperature = m['k'], m['temperature']
        self.rec = _record(self.k)
        self.count = m['count']
        n = math_n = 0
        for d in m['documents']:
            if d['offset'] != n or type(d['length']) is not int or d['length'] <= 0 or d['domain'] not in ('math','text','code','other'):
                raise ValueError('invalid document index')
            n += d['length']
            math_n += d['length'] if d['domain'] == 'math' else 0
        if (n <= 0 or n != self.count or math_n != m['math_bytes'] or math_n*100 > n*15
                or m['math_share'] != math_n/n or m['overlap_window'] != 32 or m['overlap_count'] != 0
                or not m['heldout_sha256'] or m['record_bytes'] != self.rec.size):
            raise ValueError('invalid cache metadata')
        self.records = self.path/'records.bin'
        if self.records.stat().st_size != n*self.rec.size or _file_sha(self.records) != m['records_sha256']:
            raise ValueError('record custody mismatch')

    def read_document(self, index: int, data: bytes, *, start=0, length=None) -> CachedByteBatch:
        if not 0 <= index < len(self.manifest['documents']):
            raise IndexError(index)
        d = self.manifest['documents'][index]
        if len(data) != d['length'] or _sha(data) != d['sha256']:
            raise ValueError('document alignment mismatch')
        length = len(data)-start if length is None else length
        if start < 0 or length <= 0 or start+length > len(data):
            raise ValueError('invalid range')
        with self.records.open('rb') as f:
            f.seek((d['offset']+start)*self.rec.size)
            raw = f.read(length*self.rec.size)
        if len(raw) != length*self.rec.size:
            raise ValueError('short record read')
        vals = list(self.rec.iter_unpack(raw))
        k = self.k
        ids = torch.tensor([v[:k] for v in vals], dtype=torch.uint8)
        p = torch.tensor([v[k:2*k] for v in vals], dtype=torch.float16)
        tail = torch.tensor([v[-1] for v in vals], dtype=torch.float32)
        _validate_batch(CachedByteBatch(ids, p, tail, self.temperature))
        return CachedByteBatch(ids, p, tail, self.temperature)


def _validate_batch(batch):
    ids, p, tail = batch.ids, batch.probabilities, batch.tail_mass
    if ids.ndim < 1 or ids.shape[-1] not in (8,16) or ids.dtype != torch.uint8 or p.shape != ids.shape or tail.shape != ids.shape[:-1]:
        raise ValueError('invalid sparse batch shape/dtype')
    s = ids.sort(dim=-1).values
    if (s[...,1:] == s[...,:-1]).any():
        raise ValueError('duplicate byte IDs')
    if not torch.isfinite(p).all() or not torch.isfinite(tail).all() or (p < 0).any() or (tail < 0).any() or (tail > 1).any() or (p.float().sum(-1) <= 0).any():
        raise ValueError('invalid cached masses')


class ByteKLDistillationLoss(nn.Module):
    """Training-only loss. No parameters/buffers; no inference integration.

    Cache q is already at declared T (exporter defines temperature convention).
    Quantized top probabilities are rescaled to 1-tail; omitted bytes uniform.
    All active-loss arithmetic is FP32, including under BF16 autocast.
    Inputs contain valid next-byte targets only (no padding/ignore rows).
    """
    def __init__(self, alpha=0., temperature=1.):
        super().__init__()
        if not math.isfinite(alpha) or not 0 <= alpha <= 1 or not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('invalid loss configuration')
        self.alpha, self.temperature = float(alpha), float(temperature)

    def forward(self, logits, targets, cached: CachedByteBatch | None = None):
        # Deliberately first: preserve native CE dtype/kernel and ignore cache entirely.
        if self.alpha == 0.:
            return F.cross_entropy(logits.reshape(-1, V), targets.reshape(-1))
        if cached is None or cached.temperature != self.temperature or logits.shape != (*targets.shape, V) or cached.ids.shape[:-1] != targets.shape:
            raise ValueError('cache/temperature/target alignment mismatch')
        if targets.numel() == 0 or (targets < 0).any() or (targets >= V).any():
            raise ValueError('active loss requires valid unpadded byte targets')
        _validate_batch(cached)
        with torch.autocast(device_type=logits.device.type, enabled=False):
            z = logits.float()
            ce = F.cross_entropy(z.reshape(-1,V), targets.reshape(-1))
            ids = cached.ids.to(device=z.device, dtype=torch.long)
            p = cached.probabilities.to(device=z.device, dtype=torch.float32).detach()
            tail = cached.tail_mass.to(device=z.device, dtype=torch.float32).detach()
            p = p / p.sum(-1, keepdim=True) * (1-tail.unsqueeze(-1))
            logq = F.log_softmax(z / self.temperature, dim=-1)
            selected = logq.gather(-1, ids)
            tail_each = tail / (V-ids.shape[-1])
            top = (torch.special.xlogy(p,p) - p*selected).sum(-1)
            # Sum log-probs of the complement without constructing a dense teacher.
            tail_term = (V-ids.shape[-1])*torch.special.xlogy(tail_each,tail_each) - tail_each*(logq.sum(-1)-selected.sum(-1))
            kl = (top+tail_term).mean()
            return (1-self.alpha)*ce + self.alpha*self.temperature**2*kl
