"""Frozen five-seed boundary-only differential attention CPU comparison."""
import argparse
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from torch.nn import functional as F

from benchmarks.dev_artifacts import atomic,digest
from benchmarks.phase55_epistemic_memory import git
from benchmarks.phase65_boundary_compute_gate import cli_parity,training_parity
from benchmarks.phase65_corpus import DOMAINS,WEIGHTS,build,windows
from benchmarks.prefix_causality_dev import run,run_boundary
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified

BASE='54c243dfbffe9a9f3efff72e38706d9640ffb7b0'
RELEASE='cfd3308d988a2901ef4f95a454d0f6ab42f8439c'
PROTOCOL=ROOT/'docs/PHASE67_DIFF_ATTENTION_PREREG.md'
MANIFEST=ROOT/'docs/PHASE67_CORPUS_MANIFEST.json'
SEEDS=(7901,7902,7903,7904,7905)
STEPS,CONTEXT,MAX_CONTEXT=64,64,256


def corpus():
    fit,check,manifest=build()
    streams={f'{split}/{domain}':windows(raw) for split,group in [('fit',fit),('check',check)]
             for domain,raw in group.items()}
    overlap={f'{left}:{right}':len(streams[left]&streams[right])
             for left,right in itertools.combinations(streams,2)}
    if any(overlap.values()):
        raise ValueError('shared 32-byte corpus windows')
    shares={split:len(group['math'])/sum(map(len,group.values())) for split,group in [('fit',fit),('check',check)]}
    if any(share>0.15 for share in shares.values()):
        raise ValueError('math byte cap exceeded')
    manifest.update(all_stream_pair_shared_32_byte_windows=overlap,math_byte_share=shares,
                    external_packs='not supplied or consumed; no external leakage qualification')
    return fit,check,manifest


def batches(seed,fit):
    rng=random.Random(f'phase67-batches:{seed}')
    result=[]
    for _ in range(STEPS):
        batch=[]
        for domain,raw in fit.items():
            for _ in range(WEIGHTS[domain]//5):
                start=rng.randrange(len(raw)-CONTEXT)
                batch.append(list(raw[start:start+CONTEXT+1]))
        result.append(torch.tensor(batch))
    return result


def init(seed,enabled):
    torch.manual_seed(seed)
    return NexusExpanseByteCore(dim=64,n_layers=4,n_heads=4,ffn_mult=2,max_seq_len=MAX_CONTEXT,
                               enable_skip=False,dropout=0.0,use_sdpa=True,boundary_upper_start=2,
                               boundary_stride_cap=16,diff_attn_upper=enabled)


def train(seed,enabled,data,count):
    model=init(seed,enabled)
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.003)
    times=[]
    for batch in data[:count]:
        start=time.perf_counter_ns()
        optimizer.zero_grad(set_to_none=True)
        logits=model.forward_neural(batch[:,:-1])[0]
        F.cross_entropy(logits.flatten(0,1),batch[:,1:].reshape(-1)).backward()
        optimizer.step()
        times.append(time.perf_counter_ns()-start)
    return model.eval(),times


@torch.inference_mode()
def measure(model,check):
    scores,total_nll,total_targets={},0.0,0
    for domain,raw in check.items():
        nll,count=0.0,0
        for start in range(0,len(raw)-1,CONTEXT):
            row=raw[start:start+CONTEXT+1]
            active=len(row)-1
            data=torch.tensor([list(row.ljust(CONTEXT+1,b'\0'))])
            logits=model.forward_neural(data[:,:-1])[0]
            nll+=float(F.cross_entropy(logits[0,:active],data[0,1:active+1],reduction='sum'))
            count+=active
        scores[domain]=nll/(count*math.log(2))
        total_nll+=nll
        total_targets+=count
    return dict(aggregate=total_nll/(total_targets*math.log(2)),domains=scores,bytes=total_targets)


@torch.inference_mode()
def diagnostics(model,check,path):
    raw,checks=snapshot_checks(NexusExpanseUnified(model,default_model().reader.counts),snapshot_quant='int8')
    path.write_bytes(raw)
    verify=json.loads(subprocess.check_output([sys.executable,'-m','nexus_expanse.cli','verify','--snapshot',str(path)],cwd=ROOT))
    quantized=NexusExpanseUnified.restore(raw).backbone
    totals={name:dict(max_abs=0.0,outliers=0,elements=0) for name in ('context','projected')}
    def collect(name,tensor):
        x=tensor.detach().float()
        row=totals[name]
        row['max_abs']=max(row['max_abs'],float(x.abs().max()))
        threshold=6.0*torch.sqrt(x.square().mean(-1,keepdim=True)+1e-12)
        row['outliers']+=int((x.abs()>threshold).sum())
        row['elements']+=x.numel()
    handles=[]
    for layer in model.layers[model.boundary_upper_start:]:
        handles.append(layer.attn.out_proj.register_forward_pre_hook(lambda _m,args:collect('context',args[0])))
        handles.append(layer.attn.out_proj.register_forward_hook(lambda _m,_args,out:collect('projected',out)))
    mae,mse,count=0.0,0.0,0
    by_domain={}
    try:
        for domain,source in check.items():
            tokens=torch.tensor([list(source[:MAX_CONTEXT])])
            full=model.forward_neural(tokens)[0]
            low=quantized.forward_neural(tokens)[0]
            error=full-low
            mae+=float(error.abs().sum())
            mse+=float(error.square().sum())
            count+=error.numel()
            by_domain[domain]=dict(logit_mae=float(error.abs().mean()),logit_mse=float(error.square().mean()))
    finally:
        for handle in handles:
            handle.remove()
    for row in totals.values():
        row['outlier_ratio']=row['outliers']/row['elements']
    return dict(snapshot_sha256=hashlib.sha256(raw).hexdigest(),snapshot_bytes=len(raw),checks=checks,
                cli_verify=verify,upper_activations=totals,outlier_definition='abs(x)>6*per-vector RMS, eps=1e-12',
                fp32_int8=dict(logit_mae=mae/count,logit_mse=mse/count,domains=by_domain))


@torch.inference_mode()
def replay(model,path):
    sequence=list(range(256))+list(range(32))
    quantized=NexusExpanseUnified.restore(path.read_bytes()).backbone
    diffs={}
    for name,active in [('fp32',model),('int8',quantized)]:
        full=active.forward_neural(torch.tensor([sequence]))[0][0]
        for fast in (False,True):
            cache=active.new_kv_cache(fast_kv_cache=fast)
            maximum=0.0
            for t,byte in enumerate(sequence):
                maximum=max(maximum,float((cache.append(byte)-full[t]).abs().max()))
            diffs[f'{name}_{"fast" if fast else "standard"}_logits']=maximum
    raw=path.read_bytes()
    repacks=[]
    live_diff=0.0
    for fast in (False,True):
        active=NexusExpanseUnified.restore(raw,fast_kv_cache=fast)
        for t,byte in enumerate(sequence):
            active.step(byte,adapt=False)
            if t in (15,31,255,256,287):
                live=active.snapshot(snapshot_quant='int8')
                restored=NexusExpanseUnified.restore(live,fast_kv_cache=not fast)
                repacks.append(restored.snapshot(snapshot_quant='int8')==live)
                live_diff=max(live_diff,float((restored.stream.append(255)-active.stream.append(255)).abs().max()))
                active=NexusExpanseUnified.restore(live,fast_kv_cache=fast)
    return dict(max_diffs=diffs,live_cursor_logit_max_diff=live_diff,int8_repacks_exact=all(repacks),raw_bytes=288)


@torch.inference_mode()
def footprint(control,candidate,check):
    result={}
    for domain,raw in check.items():
        caches=[model.new_kv_cache() for model in (control,candidate)]
        for byte in raw[:MAX_CONTEXT]:
            for cache in caches:
                cache.append(byte)
        shapes=[[(tuple(k.shape),tuple(v.shape)) for k,v in cache.kv] for cache in caches]
        result[domain]=dict(control_bytes=caches[0].tensor_bytes,candidate_bytes=caches[1].tensor_bytes,
                            identical_shapes=shapes[0]==shapes[1],upper_slots=caches[1].upper_slots,
                            upper_byte_ratio=max(caches[1].upper_slots)/MAX_CONTEXT)
    return result


def compare_seed(seed,fit,check,artifacts):
    data=batches(seed,fit)
    initial=[init(seed,enabled) for enabled in (False,True)]
    shared=all(torch.equal(t,initial[1].state_dict()[key]) for key,t in initial[0].state_dict().items())
    if not shared:
        raise ValueError('shared initialization differs')
    params=[sum(p.numel() for p in model.parameters()) for model in initial]
    del initial
    order=(False,True) if seed%2 else (True,False)
    for enabled in order:
        train(seed,enabled,data,2)
    arms={enabled:train(seed,enabled,data,STEPS) for enabled in order}
    budget=min(sum(times) for model,times in arms.values())
    reports={}
    artifacts.mkdir()
    for enabled in (False,True):
        model,times=arms[enabled]
        elapsed,updates=0,0
        for duration in times:
            if elapsed+duration>budget:
                break
            elapsed+=duration
            updates+=1
        equal_steps=measure(model,check)
        if updates==STEPS:
            equal_wall=equal_steps
        else:
            matched,_=train(seed,enabled,data,updates)
            equal_wall=measure(matched,check)
        path=artifacts/('diff-int8.pt' if enabled else 'control-int8.pt')
        reports[enabled]=dict(equal_steps=equal_steps,equal_wall=equal_wall,wall_updates=updates,
                              wall_elapsed_ns=elapsed,step_times_ns=times,seconds=sum(times)/1e9,
                              parameters=params[int(enabled)],diagnostics=diagnostics(model,check,path),
                              replay=replay(model,path))
    control,candidate=reports[False],reports[True]
    ratio=candidate['seconds']/control['seconds']
    deltas={condition:dict(aggregate=candidate[condition]['aggregate']-control[condition]['aggregate'],
                          **{domain:candidate[condition]['domains'][domain]-control[condition]['domains'][domain] for domain in DOMAINS})
            for condition in ('equal_steps','equal_wall')}
    kv=footprint(arms[False][0],arms[True][0],check)
    exact=all(all(diff==0.0 for diff in row['replay']['max_diffs'].values())
              and row['replay']['live_cursor_logit_max_diff']==0.0 and row['replay']['int8_repacks_exact']
              and row['diagnostics']['cli_verify']['status']=='PASS' for row in reports.values())
    criteria={condition:deltas[condition]['aggregate']<0.0 and all(deltas[condition][d]<=0.0 for d in ('prose','code','instruction'))
              for condition in ('equal_steps','equal_wall')}
    criteria.update(speed=ratio<=1.10,zero_extra_kv=all(row['identical_shapes'] and row['control_bytes']==row['candidate_bytes'] for row in kv.values()),
                    near_parameter_match=params[1]<=1.01*params[0],exact_replay=exact)
    return dict(seed=seed,shared_initial_weights_equal=shared,control=control,differential=candidate,
                shared_wall_budget_ns=budget,bpb_deltas=deltas,step_time_ratio=ratio,kv=kv,criteria=criteria)


def boundary_flag_off(work,base):
    program="""
import sys
from pathlib import Path
import torch
from nexus_expanse.cli import default_model
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.unified import NexusExpanseUnified
torch.manual_seed(67)
extra=dict(diff_attn_upper=False) if sys.argv[2]=='candidate' else {}
m=NexusExpanseByteCore(dim=32,n_layers=2,n_heads=4,ffn_mult=2,max_seq_len=32,
                       dropout=0.0,enable_skip=False,boundary_upper_start=1,**extra).eval()
r=NexusExpanseUnified(m,default_model().reader.counts)
p=Path(sys.argv[1]); p.mkdir()
with torch.inference_mode():
    torch.save(m.forward_neural(torch.arange(64)[None])[0],p/'logits.pt')
for quant in ('fp32','int8'):
    (p/(quant+'.pt')).write_bytes(r.snapshot(snapshot_quant=quant))
"""
    paths=[work/name for name in ('base','candidate')]
    for repo,path in zip((base,ROOT),paths,strict=True):
        subprocess.run([sys.executable,'-c',program,str(path),path.name],cwd=repo,check=True)
    result={name:(paths[0]/name).read_bytes()==(paths[1]/name).read_bytes() for name in ('logits.pt','fp32.pt','int8.pt')}
    training=work/'training'
    training.mkdir()
    result.update(training_parity(training,base))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base',type=Path,required=True)
    parser.add_argument('--release',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    base,release,out=args.base.resolve(),args.release.resolve(),args.out.resolve()
    if (git(ROOT,'status','--porcelain') or git(base,'status','--porcelain') or git(release,'status','--porcelain')
        or git(base,'rev-parse','HEAD')!=BASE or git(release,'rev-parse','HEAD')!=RELEASE
        or out.is_relative_to(ROOT) or out.exists() or out.with_suffix('.intent.json').exists()):
        parser.error('use clean frozen source/base/release and a new external receipt')
    subprocess.run(['git','merge-base','--is-ancestor',BASE,'HEAD'],cwd=ROOT,check=True)
    if os.environ.get('PYTHONHASHSEED')!='0':
        parser.error('set PYTHONHASHSEED=0')
    fit,check,manifest=corpus()
    if manifest!=json.loads(MANIFEST.read_bytes()):
        raise ValueError('corpus manifest differs from preregistration')
    binding=dict(frozen_commit=git(ROOT,'rev-parse','HEAD'),source_tree=git(ROOT,'rev-parse','HEAD^{tree}'),base_commit=BASE,
                 release_commit=RELEASE,protocol_sha256=digest(PROTOCOL),runner_sha256=digest(Path(__file__)),manifest_sha256=digest(MANIFEST))
    atomic(out.with_suffix('.intent.json'),binding)
    artifacts=out.parent/(out.stem+'-artifacts')
    artifacts.mkdir()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    with tempfile.TemporaryDirectory(prefix='phase67-base-') as tmp:
        off_base=boundary_flag_off(Path(tmp),base)
    with tempfile.TemporaryDirectory(prefix='phase67-release-') as tmp:
        off_release=cli_parity(Path(tmp),release,os.environ.copy())
        off_release.update(training_parity(Path(tmp),release))
    prefixes=dict(legacy=run(),boundary_off=run_boundary(False),boundary_diff=run_boundary(True))
    rows=[]
    with forbid_donor_forward() as guard:
        for seed in SEEDS:
            row=compare_seed(seed,fit,check,artifacts/str(seed))
            atomic(artifacts/f'{seed}.json',row)
            rows.append(row)
            print(json.dumps({key:row[key] for key in ('seed','step_time_ratio','bpb_deltas','criteria')}),flush=True)
    counts={key:sum(row['criteria'][key] for row in rows) for key in rows[0]['criteria']}
    engineering=dict(prefix_exact=all(p['max_diff']==0.0 and not p['fails'] for p in prefixes.values()),
                     flag_off=all(off_base.values()) and all(off_release.values()),zero_donor=guard.donor_forward_calls==0,
                     exact_replay=counts['exact_replay']==5,zero_extra_kv=counts['zero_extra_kv']==5,
                     near_parameter_match=counts['near_parameter_match']==5)
    scientific=all(counts[key]>=4 for key in ('equal_steps','equal_wall','speed'))
    atomic(out,dict(schema='nexus-phase67-diff-attention-dev-v1',**binding,device='cpu',threads=1,torch=str(torch.__version__),
                    steps=STEPS,training_context=CONTEXT,max_context=MAX_CONTEXT,corpus=manifest,rows=rows,
                    flag_off_base=off_base,flag_off_release=off_release,prefixes=prefixes,criteria_seed_counts=counts,
                    donor_forward_calls=guard.donor_forward_calls,engineering_checks=engineering,
                    mean_step_time_ratio=sum(row['step_time_ratio'] for row in rows)/5,
                    mean_bpb_deltas={condition:{key:sum(row['bpb_deltas'][condition][key] for row in rows)/5 for key in ('aggregate',*DOMAINS)}
                                     for condition in ('equal_steps','equal_wall')},
                    measured_gate='PASS' if scientific and all(engineering.values()) else 'FAIL',deployment='NOT_PROMOTED'))


if __name__=='__main__':
    main()
