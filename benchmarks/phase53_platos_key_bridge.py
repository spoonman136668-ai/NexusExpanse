"""Frozen CPU functional key-swap gate for local latent bridges."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import torch
import torch.nn.functional as F
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from benchmarks.dev_artifacts import atomic,digest
from benchmarks.gate17_gpu_scaling_harness import git,build_unified,STREAM
from nexus_expanse.core import NexusExpanseByteCore
from nexus_expanse.donor_assimilation import forbid_donor_forward
from nexus_expanse.jepa import state_hash
from nexus_expanse.latent_bridge import fit_bridge,load_bridge,paired_logits
from nexus_expanse.snapshot_io import snapshot_checks
from nexus_expanse.unified import NexusExpanseUnified
BASE='b7109c1ada5a462376fbf3ddaab6e2929dbcb397'
PREREG='docs/PHASE53_PLATOS_KEY_BRIDGE_PREREG.md'


def train(seed):
    torch.manual_seed(seed)
    model=NexusExpanseByteCore(dim=32,n_layers=2,n_heads=4,ffn_mult=2,max_seq_len=16,
                              ffn_kind='dense',untied_readout=True,use_sdpa=True,enable_skip=False,dropout=0.)
    prompts=torch.tensor([list(f'K{i:02}='.encode()) for i in range(32)])
    labels=torch.arange(32)+65
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    model.train()
    for _ in range(160):
        optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(model.forward_neural(prompts)[0][:,-1],labels)
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
    native=build_unified(model.eval(),{STREAM:b' '.join(bytes(row.tolist()) for row in prompts)})
    return native.snapshot(snapshot_quant='int8'),prompts,labels


def seed_run(root,seed):
    a,prompts,labels=train(seed);b,_,_=train(seed+10000)
    source_path,target_path=root/'source.pt',root/'target.pt'
    source_path.write_bytes(a);target_path.write_bytes(b)
    align=root/'align.jsonl'
    align.write_text(''.join(json.dumps({'prompt':bytes(row.tolist()).decode()})+'\n' for row in prompts[:16]))
    bridge=root/'bridge.pt'
    custody=fit_bridge(source_path,target_path,align,1,1,bridge)
    artifact,source,target=load_bridge(bridge,b)
    before=[state_hash(core) for core in (source,target)]
    random=torch.Generator().manual_seed(seed+20000)
    rotation,_=torch.linalg.qr(torch.randn(32,32,generator=random,dtype=torch.float64))
    controls={'bridge':artifact,'unrotated':dict(artifact,R=torch.eye(32,dtype=torch.float64)),
              'random':dict(artifact,R=rotation)}
    scores={}
    with torch.inference_mode():
        # The same held intervention keys are known facts in both training tables.
        # A's key is paired with a different B key at the identical byte offset.
        check=prompts[16:];source_check=check.roll(1,0);expected=labels[16:].roll(1,0)
        source_accuracy=float((source.forward_neural(source_check)[0][:,-1].argmax(-1)==expected).float().mean())
        target_accuracy=float((target.forward_neural(check)[0][:,-1].argmax(-1)==labels[16:]).float().mean())
        for name,control in controls.items():
            logits=paired_logits(source,target,source_check,check,control)
            scores[name]=float((logits[:,-1].argmax(-1)==expected).float().mean())
        maximum=0.
        for probe in range(100):
            rng=torch.Generator().manual_seed(seed*100+probe)
            tokens=torch.randint(256,(1,12),generator=rng)
            changed=tokens.clone();changed[:,6:]=(changed[:,6:]+31)%256
            x=paired_logits(source,target,tokens,tokens,artifact)[:,:6]
            y=paired_logits(source,target,changed,changed,artifact)[:,:6]
            short=paired_logits(source,target,tokens[:,:6],tokens[:,:6],artifact)
            maximum=max(maximum,(x-y).abs().max().item(),(x-short).abs().max().item())
    after=[state_hash(core) for core in (source,target)]
    checks=[]
    for raw in (a,b):
        _,receipt=snapshot_checks(NexusExpanseUnified.restore(raw));checks.append(receipt)
    invariant=before==after and maximum==0. and all(c['exact_state'] and c['round_trip_probabilities']==0. and not any(c['parity'].values()) for c in checks)
    passed=scores['bridge']>=.30 and all(scores['bridge']-scores[k]>=.25 for k in ('random','unrotated')) and invariant
    return dict(seed=seed,accuracy=scores,source_native_accuracy=source_accuracy,target_native_accuracy=target_accuracy,
                passed=passed,zero_weight_mutation=before==after,weight_hashes=before,prefix_max_diff=maximum,
                prefix_probes=100,int8=checks,provenance=custody)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);out=p.parse_args().out.resolve()
    source=git('rev-parse','HEAD').decode().strip()
    if git('status','--porcelain') or git('rev-parse','HEAD^').decode().strip()!=BASE or out.exists() or out.is_relative_to(ROOT):
        p.error('run clean frozen Phase 53 source with a fresh external output')
    binding=dict(source_commit=source,source_tree=git('rev-parse','HEAD^{tree}').decode().strip(),prereg_sha256=digest(ROOT/PREREG))
    atomic(out.with_suffix('.intent.json'),binding)
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    results=[]
    with forbid_donor_forward() as guard,tempfile.TemporaryDirectory(prefix='phase53-') as temp:
        for seed in range(6501,6506):
            path=Path(temp)/str(seed);path.mkdir()
            results.append(seed_run(path,seed));print('Scored',seed,flush=True)
    wins=sum(r['passed'] for r in results)
    result=dict(schema='nexus-phase53-platos-key-bridge-v1',**binding,seeds=results,wins=wins,
                gate='PASS' if wins>=4 and guard.donor_forward_calls==0 else 'FAIL',donor_forward_calls=guard.donor_forward_calls)
    atomic(out,result);print(json.dumps(result))
if __name__=='__main__':main()
