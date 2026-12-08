"""New schema: native biased stem + residual experts; native INT8 weight codec.

No compatibility claim for original phase165-int8-v1 or native unified runtime
snapshots. This is a neural-only artifact; no active reader or memory state.
"""
import hashlib
import os
import tempfile
from pathlib import Path
import torch
from residual_upcycler import ResidualCore, SCHEMA, SOURCE_SHA, PROTOTYPE_SHA

LIMIT = 2_000_000_000

def native_config(model):
    m=model.base
    return dict(n_layers=len(m.layers), dim=m.dim, n_heads=m.layers[4].attn.num_heads,
                ffn_mult=2, ffn_kind='dense', max_seq_len=m.max_seq_len,
                lower_dim=m.lower_dim, lower_heads=m.lower_heads, boundary_upper_start=4,
                boundary_mode=m.boundary_mode, boundary_stride_cap=m.boundary_stride_cap,
                untied_readout=m.readout is not None, dropout=0., use_sdpa=m.use_sdpa,
                fixed_eval_geometry=m.fixed_eval_geometry)

def _header(model):
    return dict(schema=SCHEMA,source_pin=SOURCE_SHA,prototype_pin=PROTOTYPE_SHA,
                config=native_config(model),skip=[layer.ffn.enable_skip for layer in model.base.layers],
                residual_hidden=model.residual_hidden,full=model.full,quant='int8')

def _state(model):
    if any(p.dtype!=torch.float32 or p.device.type!='cpu' or not torch.isfinite(p).all() for p in model.parameters()):
        raise ValueError('export requires finite FP32 CPU master weights')
    return model.state_dict()

def _codec():
    from nexus_expanse.snapshot_quant import pack_weights,unpack_weights
    return pack_weights,unpack_weights

@torch.no_grad()
def save(model,path,*,source_sha256):
    """Atomically save; no mutation of model. Record native checkpoint lineage."""
    if not isinstance(source_sha256,str) or len(source_sha256)!=64 or any(c not in '0123456789abcdef' for c in source_sha256):
        raise ValueError('lowercase source SHA-256 required')
    pack,_=_codec();state=_state(model);scales=pack(model,state,'int8')
    payload=dict(header=_header(model),source_sha256=source_sha256,state=state,scales=scales)
    path=Path(path);fd,tmp=tempfile.mkstemp(prefix='.phase165-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            torch.save(payload,f);f.flush();os.fsync(f.fileno())
        if os.stat(tmp).st_size>LIMIT: raise ValueError('snapshot exceeds limit')
        digest=_digest(tmp);os.replace(tmp,path);return digest
    finally:
        if os.path.exists(tmp): os.unlink(tmp)

def _digest(path):
    with open(path,'rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

@torch.no_grad()
def load(path,*,expected_header,expected_sha256,expected_source_sha256):
    """Explicit caller-approved configuration and content digest; weights-only loader."""
    from nexus_expanse.core import NexusExpanseByteCore
    path=Path(path)
    with path.open('rb') as f:
        if not 0<os.fstat(f.fileno()).st_size<=LIMIT or hashlib.file_digest(f,'sha256').hexdigest()!=expected_sha256:
            raise ValueError('snapshot size or SHA-256 mismatch')
        f.seek(0);payload=torch.load(f,map_location='cpu',weights_only=True)
    if set(payload)!= {'header','source_sha256','state','scales'} or payload['header']!=expected_header or payload['source_sha256']!=expected_source_sha256:
        raise ValueError('snapshot schema/config/source mismatch')
    header=payload['header'];config=header['config']
    if header['schema']!=SCHEMA or header['source_pin']!=SOURCE_SHA or header['prototype_pin']!=PROTOTYPE_SHA or header['quant']!='int8':
        raise ValueError('snapshot version or source pin mismatch')
    if len(header['skip'])!=16 or any(type(x) is not bool for x in header['skip']): raise ValueError('invalid skip flags')
    with torch.random.fork_rng(devices=[]):
        parent=NexusExpanseByteCore(**config,enable_skip=True)
        for layer,enable in zip(parent.layers,header['skip'],strict=True):layer.ffn.enable_skip=enable
        model=ResidualCore(parent,full=header['full'],residual_hidden=header['residual_hidden'],copy_parent=False)
    _,unpack=_codec();state=payload['state'];unpack(model,state,'int8',payload['scales']);model.load_state_dict(state,strict=True)
    if any(not torch.isfinite(p).all() for p in model.parameters()): raise ValueError('nonfinite decoded weights')
    for layer in model.base.layers:
        if torch.isnan(layer.ffn.tau_eval).any(): raise ValueError('invalid gate threshold')
    return model.eval()

@torch.no_grad()
def quantized_reference(model):
    """Disposable exact reference, not FP32-vs-INT8 equality."""
    from copy import deepcopy
    pack,unpack=_codec();ref=deepcopy(model);state=_state(ref);scales=pack(ref,state,'int8')
    unpack(ref,state,'int8',scales);ref.load_state_dict(state,strict=True);return ref.eval()
