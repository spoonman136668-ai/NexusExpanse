"""Offline source-verified DEV CLI; explicit SHA, no overwrite or implicit training."""
import argparse
import json
import random
from pathlib import Path
import torch
from residual_upcycler import load_native,verify_zero_shock,budget,Session
from residual_snapshot import save,load,quantized_reference,_header

def _main(guard):
    p=argparse.ArgumentParser();p.add_argument('source',type=Path);p.add_argument('--source-sha256',required=True);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--router-jitter',type=float,default=0.);p.add_argument('--seed',type=int,default=165)
    a=p.parse_args()
    if a.out.exists() or a.out.resolve()==a.source.resolve():p.error('new output path required')
    torch.set_num_threads(1)
    source,model=load_native(a.source,sha256=a.source_sha256,seed=a.seed,router_jitter=a.router_jitter)
    if model.context<1024: raise ValueError('native learned position table is shorter than 1024; do not silently expand it')
    rng=random.Random(165)
    # Include varied structural/non-structural and NUL/high-byte probes.
    probes=[bytes(rng.randrange(256) for _ in range(1+i%9)) for i in range(100)]
    zero=verify_zero_shock(source.backbone,model,probes)
    # Exact prefix gate in both precision modes, independently restarted sessions.
    prefix={}
    for dtype in (torch.float32,torch.bfloat16):
        diff=0.
        for raw in probes:
            x=Session(model,kv_dtype=dtype).prefill(raw)
            y=Session(model,kv_dtype=dtype).prefill(raw+b'\x00.\xff')[:len(raw)]
            if not torch.isfinite(x).all() or not torch.isfinite(y).all(): raise RuntimeError('nonfinite prefix logits')
            diff=max(diff,float((x-y).abs().max()))
        if diff!=0.:raise RuntimeError(f'prefix violation {dtype}: {diff}')
        prefix[str(dtype)]=diff
    count=sum(p.numel() for p in model.parameters())
    print(json.dumps(dict(parameters=count,context=model.context,step0_max_abs_logit_diff=zero,prefix100=prefix,
                          analytical_vram={n:{'adamw':budget(count,n),'idealized_8bit':budget(count,n,moments_bytes=2)} for n in (384,512,1024)},
                          context_1024_supported=model.context>=1024),indent=2),flush=True)
    # No unverified artifact at final path. Quantization reference can require
    # several GiB host RAM; no CUDA or optimizer use in this CLI.
    tmp=a.out.with_name(a.out.name+'.unqualified')
    if tmp.exists():raise FileExistsError(tmp)
    digest=save(model,tmp,source_sha256=a.source_sha256.lower())
    ref=quantized_reference(model)
    restored=load(tmp,expected_header=_header(model),expected_sha256=digest,expected_source_sha256=a.source_sha256.lower())
    replay=0.
    for dtype in (torch.float32,torch.bfloat16):
        for raw in probes[:8]:
            x=Session(ref,kv_dtype=dtype).prefill(raw);y=Session(restored,kv_dtype=dtype).prefill(raw)
            if not torch.isfinite(x).all() or not torch.isfinite(y).all(): raise RuntimeError('nonfinite snapshot replay logits')
            replay=max(replay,float((x-y).abs().max()))
    if replay!=0.:raise RuntimeError(f'INT8 replay mismatch: {replay}; preserved {tmp}')
    repack=tmp.with_name(tmp.name+'.repack')
    if repack.exists():raise FileExistsError(repack)
    repacked=save(restored,repack,source_sha256=a.source_sha256.lower())
    if repacked!=digest:raise RuntimeError('INT8 byte repack mismatch; preserved outputs')
    # Fail closed if target appeared while running (hardlink avoids overwrite).
    import os
    if guard.donor_forward_calls: raise RuntimeError('donor execution detected')
    os.link(tmp,a.out);tmp.unlink();repack.unlink()
    print(json.dumps(dict(snapshot_sha256=digest,int8_replay_diff=replay,int8_repack_exact=True,donor_forward_calls=guard.donor_forward_calls,
                          engineering='DEVELOPMENT_NEURAL_ONLY',science='UNVERIFIED',deployment='NOT_PERFORMED'),indent=2))

def main():
    from nexus_expanse.donor_assimilation import forbid_donor_forward
    with forbid_donor_forward() as guard: _main(guard)

if __name__=='__main__':main()
