"""Closed-form bridges between frozen local native attention snapshots."""
from collections import deque
import hashlib
import math
from pathlib import Path
import torch
from benchmarks.dev_artifacts import save_pt
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import read_snapshot
from nexus_expanse.unified import NexusExpanseUnified

SCHEMA = 'nexus-latent-bridge-v1'
MAX_ALIGN = 16_384
MAX_ARTIFACT = 16_000_000

def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def native(raw):
    model = NexusExpanseUnified.restore(raw)
    if not isinstance(model.backbone, NexusExpanseByteCore):
        raise ValueError('latent bridges currently require native attention snapshots')
    return model.backbone


class ResidualProbe:
    decompose = False
    def __init__(self, layer, replacement=None, alpha=1.0):
        self.layer, self.replacement, self.alpha = layer, replacement, alpha
        self.rows = None
    def begin(self, initial, length):
        self.length = length
    def addition(self, layer, name, residual, update):
        return residual
    def residual(self, layer, residual):
        if layer != self.layer:
            return residual
        self.rows = residual[:, :self.length].clone()
        if self.replacement is None:
            return residual
        result = residual.clone()
        result[:, :self.length] = ((1-self.alpha)*self.rows + self.alpha*self.replacement[:, :self.length].to(residual))
        return result


def validate_layer(core, layer):
    if type(layer) is not int or not 0 <= layer < len(core.layers):
        raise ValueError('bridge layer index is outside the local backbone')


@torch.inference_mode()
def residuals(core, tokens, layer):
    validate_layer(core, layer)
    probe = ResidualProbe(layer)
    core.forward_neural(tokens, probe=probe)
    return probe.rows


@torch.inference_mode()
def fit_map(a, b):
    if a.ndim != 2 or b.ndim != 2 or len(a) != len(b) or len(a) < 2:
        raise ValueError('bridge requires at least two paired residual rows')
    a, b = a.double(), b.double()
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError('bridge anchors must be finite')
    mu_a, mu_b = a.mean(0), b.mean(0)
    za, zb = a-mu_a, b-mu_b
    u, _, vh = torch.linalg.svd(za.T @ zb, full_matrices=False)
    scale = float(zb.norm() / za.norm().clamp_min(1e-12))
    return dict(mu_A=mu_a, mu_B=mu_b, R=u @ vh, s=scale)


def mapped(rows, artifact):
    return artifact['mu_B'] + artifact['s'] * ((rows.double()-artifact['mu_A']) @ artifact['R'])


@torch.inference_mode()
def paired_logits(source, target, source_tokens, target_tokens, artifact, alpha=1.0):
    if source_tokens.shape != target_tokens.shape:
        raise ValueError('source and target must have identical causal byte offsets')
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError('bridge alpha must be finite and in [0,1]')
    rows = residuals(source, source_tokens, artifact['source_layer'])
    # Fixed projection shape preserves prefix reductions when the prefix length changes.
    padded = rows.new_zeros((len(rows), target.max_seq_len, rows.shape[-1]))
    padded[:, :rows.shape[1]] = rows
    replacement = mapped(padded, artifact)
    probe = ResidualProbe(artifact['target_layer'], replacement, alpha)
    return target.forward_neural(target_tokens, probe=probe)[0]


def fit_bridge(source_path, target_path, align_path, source_layer, target_layer, out):
    source_path, target_path, align_path = map(Path, (source_path,target_path,align_path))
    a_raw=read_snapshot(source_path,NexusExpanseUnified.SNAPSHOT_LIMIT)
    b_raw=read_snapshot(target_path,NexusExpanseUnified.SNAPSHOT_LIMIT)
    with align_path.open("rb") as stream:
        raw=stream.read(MAX_ALIGN+1)
    if not 2 <= len(raw) <= MAX_ALIGN:
        raise ValueError('alignment file must contain 2..16384 bytes')
    if align_path.suffix == '.jsonl':
        import json
        records=[]
        for line in raw.splitlines():
            if not line.strip(): continue
            row=json.loads(line)
            if not isinstance(row, dict):
                raise ValueError("alignment JSONL requires objects")
            text=row.get('text',row.get('prompt'))
            if not isinstance(text,str) or not text:
                raise ValueError('alignment JSONL requires text or prompt strings')
            records.append(text.encode())
    else:
        records=[raw]
    with forbid_donor_forward() as guard:
        source,target=native(a_raw),native(b_raw)
        validate_layer(source,source_layer);validate_layer(target,target_layer)
        window=min(source.max_seq_len,target.max_seq_len)
        left,right=[],[]
        for record in records:
            for start in range(0,len(record),window):
                tokens=torch.tensor([list(record[start:start+window])])
                left.append(residuals(source,tokens,source_layer)[0])
                right.append(residuals(target,tokens,target_layer)[0])
        artifact=dict(schema=SCHEMA,**fit_map(torch.cat(left),torch.cat(right)),source_layer=source_layer,
                      target_layer=target_layer,source_snapshot_sha256=sha(a_raw),target_snapshot_sha256=sha(b_raw),
                      source_snapshot_path=str(source_path.resolve()),target_snapshot_path=str(target_path.resolve()),
                      align_sha256=sha(raw),anchor_rows=sum(len(rows) for rows in left))
        save_pt(Path(out),artifact)
    return dict(source_snapshot_sha256=sha(a_raw),target_snapshot_sha256=sha(b_raw),
                align_sha256=sha(raw),anchor_rows=artifact['anchor_rows'],donor_forward_calls=guard.donor_forward_calls)


def load_bridge(path, target_raw):
    path=Path(path)
    if not 0 < path.stat().st_size <= MAX_ARTIFACT:
        raise ValueError('bridge artifact exceeds its byte bound')
    artifact=torch.load(path,weights_only=True,map_location='cpu')
    if artifact.get('schema') != SCHEMA or artifact.get('target_snapshot_sha256') != sha(target_raw):
        raise ValueError('bridge target snapshot SHA mismatch')
    source_raw=read_snapshot(Path(artifact['source_snapshot_path']),NexusExpanseUnified.SNAPSHOT_LIMIT,
                             artifact['source_snapshot_sha256'])
    source,target=native(source_raw),native(target_raw)
    validate_layer(source,artifact['source_layer']);validate_layer(target,artifact['target_layer'])
    for name,shape in [('mu_A',(source.dim,)),('mu_B',(target.dim,)),('R',(source.dim,target.dim))]:
        tensor=artifact.get(name)
        if not isinstance(tensor,torch.Tensor) or tensor.dtype!=torch.float64 or tensor.shape!=shape or not torch.isfinite(tensor).all():
            raise ValueError('invalid bridge matrix geometry')
    if type(artifact.get('s')) not in (float,int) or not math.isfinite(artifact['s']) or artifact['s']<0:
        raise ValueError('invalid bridge scale')
    return artifact,source,target


class BridgeStream:
    """Causal full-prefix reference path for prototype inference injection."""
    batched=False
    def __init__(self,artifact,source,target,alpha):
        if not math.isfinite(alpha) or not 0<=alpha<=1:
            raise ValueError('bridge alpha must be finite and in [0,1]')
        self.artifact,self.source,self.backbone,self.alpha=artifact,source,target,alpha
        self.history=deque(maxlen=min(source.max_seq_len,target.max_seq_len))
    def reset(self): self.history.clear()
    @property
    def tensor_bytes(self): return sum(x.numel()*x.element_size() for x in (self.artifact['R'],self.artifact['mu_A'],self.artifact['mu_B']))
    @torch.inference_mode()
    def append(self,byte):
        self.history.append(byte)
        tokens=torch.tensor([list(self.history)])
        return paired_logits(self.source,self.backbone,tokens,tokens,self.artifact,self.alpha)[0,-1]


def attach_bridge(model, target_raw, path, alpha):
    if getattr(model.stream, "device", torch.device("cpu")).type != "cpu":
        raise ValueError("latent bridge prototype currently supports CPU inference")
    artifact,source,target=load_bridge(path,target_raw)
    model.stream=BridgeStream(artifact,source,target,alpha)
    model.reader.cache=model.stream
    # Alignment offsets refer to raw observed bytes, including predictable runs.
    model.reader.minimum_probability=2.0
    model.reader.events=deque(maxlen=model.stream.history.maxlen)
    model.reset_context()
    return model
