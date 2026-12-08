"""Deterministic standalone INT8 format; never unpickles model files.

Exact replay means quantized-reference versus restored, not FP32 vs INT8.
Per-tensor symmetric quantization with canonical JSON metadata, streamed tensors.
"""
import hashlib,json,os,struct,tempfile
from dataclasses import asdict
from pathlib import Path
import torch
from nextgen_core import Core,Config
MAGIC=b'NEX165I8\x01'

def _json(obj):return json.dumps(obj,sort_keys=True,separators=(',',':'),allow_nan=False).encode()
def _read(f,n):
    b=f.read(n)
    if len(b)!=n:raise ValueError('truncated snapshot')
    return b

def _quant(t):
    x=t.detach().cpu().float().contiguous()
    if not torch.isfinite(x).all():raise ValueError('nonfinite weight')
    maxabs=x.abs().max().item();scale=maxabs/127 if maxabs else 1.
    # float32 scale is part of format. Reject underflow/overflow explicitly.
    scale=struct.unpack('<f',struct.pack('<f',scale))[0]
    if not 0<scale<float('inf'):raise ValueError('invalid scale')
    q=(x/scale).round().clamp(-127,127).to(torch.int8)
    return q,scale

@torch.no_grad()
def save(model,path,*,quantize_reference=False):
    """Atomically export; optionally replace weights with decoded INT8 values.

    The optional mutation is for constructing an explicit test reference only.
    Normal export never changes source weights. Do not use on a live session.
    """
    path=Path(path);fd,tmp=tempfile.mkstemp(prefix='.phase165-',dir=path.parent)
    try:
        with os.fdopen(fd,'wb') as f:
            f.write(MAGIC);header=_json(dict(config=asdict(model.c),format='phase165-int8-v1'))
            f.write(struct.pack('<I',len(header)));f.write(header)
            for name,t in model.state_dict().items():
                if t.dtype!=torch.float32:raise ValueError('snapshot requires FP32 master weights')
                q,scale=_quant(t);raw=q.numpy().tobytes();meta=_json(dict(name=name,shape=list(t.shape),scale=scale,sha256=hashlib.sha256(raw).hexdigest()))
                f.write(struct.pack('<I',len(meta)));f.write(meta);f.write(raw)
                if quantize_reference:t.copy_(q.float()*scale)
            f.write(b'\0'*4);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    except BaseException:
        if os.path.exists(tmp):os.unlink(tmp)
        raise

def _metadata(f):
    n=struct.unpack('<I',_read(f,4))[0]
    if not 1<=n<=65536:raise ValueError('invalid metadata size')
    return json.loads(_read(f,n))

@torch.no_grad()
def load(path,*,expected_config):
    """Require caller-approved geometry before allocation; strict names and hashes."""
    with open(path,'rb') as f:
        if _read(f,len(MAGIC))!=MAGIC:raise ValueError('invalid snapshot magic')
        if _metadata(f)!=dict(config=asdict(expected_config),format='phase165-int8-v1'):raise ValueError('unexpected configuration')
        with torch.device('meta'):m=Core(expected_config)
        m.to_empty(device='cpu')
        for name,t in m.state_dict().items():
            meta=_metadata(f)
            if set(meta)!= {'name','shape','scale','sha256'} or meta['name']!=name or meta['shape']!=list(t.shape) or type(meta['scale']) not in (int,float) or not 0<meta['scale']<float('inf'):
                raise ValueError('invalid tensor metadata')
            raw=_read(f,t.numel())
            if hashlib.sha256(raw).hexdigest()!=meta['sha256']:raise ValueError('tensor checksum mismatch')
            q=torch.frombuffer(bytearray(raw),dtype=torch.int8).reshape(t.shape)
            if (q==-128).any():raise ValueError('noncanonical quantized weight')
            t.copy_(q.float()*meta['scale'])
            if not torch.isfinite(t).all():raise ValueError('nonfinite decoded tensor')
        if _read(f,4)!=b'\0'*4 or f.read(1):raise ValueError('unexpected snapshot tail')
    return m.eval()
