"""Phase 169B: standalone CPU experiment; exact Phase 169 training reference."""
from __future__ import annotations
import argparse, hashlib, json, math, random, time, tempfile
from pathlib import Path
import torch
from torch.nn import functional as F
import phase169_reference as m

SEEDS=tuple(range(16911,16916))
ANCHOR_N=1024
BUDGET=.005
BANK_BUDGET=.001
QUANTILES=(0.,.5,.8,.9,.95,.97,.98,.99,.995,1.)
RAMPS=(.01,.025,.05)
ROOT=Path(__file__).resolve().parent
REF_ARCHIVE_SHA='5fb401bf15019b76167b80060d7669c61e50704bdf0304b7836e765dd966cebd'

def corpus(seed):
    data, manifest=m.corpus(seed)
    seen=set(); windows=set()
    for t in data.values():
        for row in t.tolist():
            raw=bytes(row); seen.add(raw); windows.update(m.windows(raw))
    rng=random.Random(seed+187655); rows=[]
    while len(rows)<ANCHOR_N:
        raw=m.record(rng,5); w=m.windows(raw)
        if len(raw)!=m.LENGTH or raw in seen or w & windows: continue
        rows.append(raw); seen.add(raw); windows.update(w)
    anchor=torch.tensor([list(x) for x in rows],dtype=torch.long)
    manifest['risk_cal/Anchor']={'sha256':m.sha(b''.join(rows)),'records':len(rows),'bytes':len(rows)*m.LENGTH}
    return data, anchor, manifest

def loss_rows(z,y):
    return F.cross_entropy(z.double().transpose(1,2),y,reduction='none').mean(1)/math.log(2)

def alpha(score,threshold,ramp):
    # Smoothstep, continuous with zero endpoint slopes.
    t=((score-threshold)/ramp).clamp(0.,1.)
    return t*t*(3-2*t)

class Router(m.Router):
    def __init__(self,base):
        super().__init__(base); self.admission={}
    def select_alpha(self,x):
        if x.shape[1]<m.WARM or not self.keys:
            return torch.full((len(x),),-1,dtype=torch.long),torch.zeros(len(x))
        p=m.prefix_keys(x)
        scores=torch.stack([p@k for k,t,r in self.keys.values()],1)
        a=torch.stack([alpha(scores[:,i],t,r) for i,(k,t,r) in enumerate(self.keys.values())],1)
        best,ix=scores.masked_fill(a<=0,-torch.inf).max(1)
        return torch.where(best.isfinite(),ix,-1),a.gather(1,ix[:,None]).squeeze(1)
    def select(self,x): return self.select_alpha(x)[0]
    @torch.no_grad()
    def logits(self,x):
        h=self.base.features(x); z=self.base.out(h)
        selected, a=self.select_alpha(x)
        for i,b in enumerate(self.banks.values()):
            for row in (selected==i).nonzero(as_tuple=True)[0].tolist():
                z[row,m.WARM-1:]+=a[row]*F.linear(h[row,m.WARM-1:],b.weight())
        return z
    def remove(self,name):
        super().remove(name); del self.admission[name]
    @torch.no_grad()
    def add(self,name,cartridge,cal,anchor):
        if name in self.banks or cartridge.core!=self.core or m.digest_model(self.base)!=self.core:
            raise ValueError('duplicate or incompatible cartridge')
        key=F.normalize(m.prefix_keys(cal).mean(0),dim=0)
        def prep(data):
            x,y=data[:,:-1],data[:,1:]; h=self.base.features(x); z=self.base.out(h)
            delta=F.linear(h[:,m.WARM-1:],cartridge.weight())
            score=m.prefix_keys(x)@key
            prev=self.logits(x); ix,_=self.select_alpha(x)
            oldscore=torch.full_like(score,-torch.inf)
            if self.keys:
                scores=torch.stack([m.prefix_keys(x)@k for k,t,r in self.keys.values()],1)
                mask=ix>=0; oldscore[mask]=scores[mask,ix[mask]]
            return y,z,delta,score,prev,oldscore,loss_rows(z,y),loss_rows(prev,y)
        a=prep(anchor); c=prep(cal)
        def eval_candidate(pack,t,r):
            y,z,delta,s,prev,oldscore,base_loss,prev_loss=pack
            aa=alpha(s,t,r); active=(aa>0).nonzero(as_tuple=True)[0]
            single=base_loss.clone(); combined=prev_loss.clone()
            if len(active):
                cand=z[active].clone(); cand[:,m.WARM-1:]+=aa[active,None,None]*delta[active]
                loss=loss_rows(cand,y[active]); single[active]=loss
                wins=s[active]>oldscore[active]
                combined[active[wins]]=loss[wins]
            return float((single-base_loss).clamp_min(0).mean()),float((combined-base_loss).clamp_min(0).mean()),float((combined-prev_loss).clamp_min(0).mean()),float((prev_loss-combined).mean())
        thresholds=sorted(set([1.,-0.01]+[float(torch.quantile(a[3],q)) for q in QUANTILES]))
        best=None; evaluated=0
        for t in thresholds:
            for r in RAMPS:
                evaluated+=1
                individual,total,incr,_=eval_candidate(a,t,r)
                if individual>BANK_BUDGET or total>BUDGET or incr>BUDGET: continue
                _,_,_,gain=eval_candidate(c,t,r)
                # Fixed tie break: lower harm, then more conservative threshold/ramp.
                rank=(gain,-total,-individual,t,r)
                if best is None or rank>best[0]: best=(rank,t,r,individual,total,incr,gain)
        if best is None: raise RuntimeError('no safe candidate, existing router unchanged')
        _,t,r,individual,total,incr,gain=best
        receipt={'threshold':t,'ramp':r,'individual_positive_damage':individual,'estimated_positive_damage':total,'estimated_incremental_positive_damage':incr,'cal_specialist_gain':gain,'candidates':evaluated,'admitted':gain>0}
        # Fail closed: no useful candidate means no bank attached.
        if gain<=0: return receipt
        self.banks[name]=cartridge; self.keys[name]=(key,t,r); self.admission[name]=receipt
        # Verify actual deployed computation rather than relying on vectorized search.
        actual_rows=loss_rows(self.logits(anchor[:,:-1]),anchor[:,1:])
        actual=float((actual_rows-a[6]).clamp_min(0).mean())
        actual_increment=float((actual_rows-a[7]).clamp_min(0).mean())
        receipt['actual_incremental_positive_damage']=actual_increment
        receipt['actual_positive_damage']=actual
        if actual>BUDGET or actual_increment>BUDGET:
            self.remove(name); receipt['admitted']=False
        return receipt

def run_seed(seed, data, anchor, manifest):
    torch.manual_seed(seed); gen=torch.Generator().manual_seed(seed+11)
    start=time.perf_counter(); base,exposure=m.train_base(data,gen); core=m.digest_model(base)
    router=Router(base); banks=[]; original=[]; max_replay=0.; mutation=False
    for d in range(5):
        bank=m.train_bank(base,data['train',d],torch.Generator().manual_seed(seed*10+d))
        assert m.digest_model(base)==core
        assert all(b.pack()==raw for b,raw in zip(banks,original))
        raw=bank.pack(); restored=m.Cartridge.unpack(raw)
        # Actual disk save/load (temp file), plus canonical bytes and logits.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bank.p169'; p.write_bytes(raw); restored=m.Cartridge.unpack(p.read_bytes())
        x=data['test',d][:8,:-1]
        max_replay=max(max_replay,m.maxdiff(m.fixed_logits(base,x,bank.weight()),m.fixed_logits(base,x,restored.weight())))
        mutation |= raw != restored.pack(); banks.append(restored); original.append(raw)
        exposure[d]+=m.BANK_STEPS*m.BATCH*m.LENGTH
    assert m.digest_model(base)==core
    hard=m.Router(base)
    for d in range(4): hard.add(m.DOMAINS[d],banks[d],data['cal',d],data['cal',5])
    with torch.no_grad():
        hard_before={m.DOMAINS[d]:m.bpb(hard.logits(data['test',d][:,:-1]),data['test',d][:,1:]) for d in (*range(4),5)}
        hard.add(m.DOMAINS[4],banks[4],data['cal',4],data['cal',5])
        hard_after={m.DOMAINS[d]:m.bpb(hard.logits(data['test',d][:,:-1]),data['test',d][:,1:]) for d in range(6)}
    admissions=[router.add(m.DOMAINS[d],banks[d],data['cal',d],anchor) for d in range(4)]
    mean=torch.stack([b.weight() for b in banks[:4]]).mean(0)
    rows={}; old_logits={}; keys_before={k:(v[0].clone(),*v[1:]) for k,v in router.keys.items()}
    with torch.no_grad():
        for d in (*range(4),5):
            x,y=data['test',d][:,:-1],data['test',d][:,1:]
            z=router.logits(x); old_logits[d]=z.clone()
            expected=list(router.banks).index(m.DOMAINS[d]) if d<4 and m.DOMAINS[d] in router.banks else -1
            rows[d]={'base':m.bpb(m.fixed_logits(base,x),y),'mean_merge':m.bpb(m.fixed_logits(base,x,mean),y),
                     'oracle':m.bpb(m.fixed_logits(base,x,banks[d].weight() if d<4 else None),y),
                     'modular':m.bpb(z,y),'routing_accuracy':float((router.select(x)==expected).float().mean()) if d==5 or m.DOMAINS[d] in router.banks else 0.}
        prefix=max(m.prefix100(router,gen),m.document_prefix100(router,data,gen))
        # Fifth is independently trained, then attached without retraining existing banks/router keys.
        admissions.append(router.add(m.DOMAINS[4],banks[4],data['cal',4],anchor))
        insertion_keys_unchanged=all(torch.equal(router.keys[k][0],v[0]) and router.keys[k][1:]==v[1:] for k,v in keys_before.items())
        prefix=max(prefix,m.prefix100(router,gen),m.document_prefix100(router,data,gen))
        for d in (*range(4),5):
            x,y=data['test',d][:,:-1],data['test',d][:,1:]
            rows[d]['after_fifth']=m.bpb(router.logits(x),y)
            expected=list(router.banks).index(m.DOMAINS[d]) if d<4 and m.DOMAINS[d] in router.banks else -1
            rows[d]['routing_accuracy_after_fifth']=float((router.select(x)==expected).float().mean()) if d==5 or m.DOMAINS[d] in router.banks else 0.
            rows[d]['swap_drift']=rows[d]['after_fifth']-rows[d]['modular']
        x,y=data['test',4][:,:-1],data['test',4][:,1:]
        fifth={'base':m.bpb(m.fixed_logits(base,x),y),'oracle':m.bpb(m.fixed_logits(base,x,banks[4].weight()),y),
               'modular':m.bpb(router.logits(x),y),'routing_accuracy':float((router.select(x)==list(router.banks).index(m.DOMAINS[4])).float().mean()) if m.DOMAINS[4] in router.banks else 0.}
        if m.DOMAINS[4] in router.banks: router.remove(m.DOMAINS[4])
        remove_diff=max(m.maxdiff(router.logits(data['test',d][:,:-1]),z) for d,z in old_logits.items())
    cross_bank=0. if all(b.pack()==raw for b,raw in zip(banks,original)) else 1.
    base_mutation=0. if m.digest_model(base)==core else 1.
    keys_unchanged=all(torch.equal(router.keys[k][0],v[0]) and router.keys[k][1:]==v[1:] for k,v in keys_before.items())
    for d in range(4):
        row=rows[d]; gain=row['base']-row['oracle']; row['oracle_gain']=gain
        row['retention']=(row['base']-row['modular'])/gain if gain>0 else None
        row['interference']=row['modular']-row['oracle']
    math_share=exposure[1]/sum(exposure)
    math_share_before_fifth=exposure[1]/(sum(exposure)-exposure[4])
    gates={'base_immutable':base_mutation==0,'bank_immutable':cross_bank==0,'int8_replay':max_replay==0 and not mutation,
           'prefix100':prefix==0,'remove_replay':remove_diff==0,'keys_immutable':keys_unchanged and insertion_keys_unchanged,'math_exposure_cap':math_share<=.15 and math_share_before_fifth<=.15,
           'oracle_gain_positive':all(rows[d]['oracle_gain']>0 for d in range(4)),
           'retention':all(rows[d]['retention'] is not None and rows[d]['retention']>=m.RETENTION for d in range(4)),
           'beats_mean':all(rows[d]['modular']<rows[d]['mean_merge'] for d in range(4)),
           'interference':all(rows[d]['interference']<=m.DRIFT for d in range(4)),
           'anchor_before':rows[5]['modular']-rows[5]['base']<=m.DRIFT,
           'anchor_after':rows[5]['after_fifth']-rows[5]['base']<=m.DRIFT,
           'anchor':rows[5]['modular']-rows[5]['base']<=m.DRIFT and rows[5]['after_fifth']-rows[5]['base']<=m.DRIFT,
           'swap_drift':all(rows[d]['swap_drift']<=m.DRIFT for d in (*range(4),5)),
           'admission':all(a['admitted'] and a['actual_positive_damage']<=BUDGET and a['actual_incremental_positive_damage']<=BUDGET for a in admissions),
           'retention_after_fifth':all(rows[d]['oracle_gain']>0 and (rows[d]['base']-rows[d]['after_fifth'])/rows[d]['oracle_gain']>=m.RETENTION for d in range(4)),
           'fifth_retention':fifth['base']>fifth['oracle'] and (fifth['base']-fifth['modular'])/(fifth['base']-fifth['oracle'])>=m.RETENTION}
    return {'seed':seed,'domains':{m.DOMAINS[d]:r for d,r in rows.items()},'fifth':fifth,'admissions':admissions,'hard_router_before':hard_before,'hard_router_after':hard_after,'gates':gates,
            'prefix100':prefix,'prefix_pairs':400,'base_mutation':base_mutation,'cross_bank_mutation':cross_bank,
            'int8_logit_diff':max_replay,'remove_logit_diff':remove_diff,'donor_forward_calls':0,'base_sha256':core,
            'bank_sha256':[m.sha(raw) for raw in original],'cartridge_bytes':len(original[0]),'math_training_byte_share':math_share,
            'math_training_byte_share_before_fifth':math_share_before_fifth,'training_byte_exposure':exposure,'base_parameters':sum(p.numel() for p in base.parameters()),
            'bank_parameters':256*m.HIDDEN,'corpus':manifest,'elapsed_seconds':time.perf_counter()-start}

ENGINEERING=m.ENGINEERING

def protocol():
    return {'phase':'169B','seeds':list(SEEDS),'source_sha256':{name:m.sha((ROOT/name).read_bytes()) for name in ('loss_budgeted_router.py','phase169_reference.py','test_loss_budgeted_router.py','test_phase169_reference.py')},
            'phase169_archive_sha256':REF_ARCHIVE_SHA,'source_repo_reference':'819d3671ca0617ea221cc53f400308496174f01b (prior AGENTS inspection only)',
            'corpora':{str(s):corpus(s)[2] for s in SEEDS},'anchor_risk_calibration_n':ANCHOR_N,'combined_positive_damage_max':BUDGET,'individual_positive_damage_max':BANK_BUDGET,'quantiles':QUANTILES,'ramps':RAMPS,
            'threshold_extra':[-.01,1.],'gain_retention_min':m.RETENTION,'heldout_drift_max':m.DRIFT,'base_steps':m.BASE_STEPS,'bank_steps':m.BANK_STEPS,'warm':m.WARM,'length':m.LENGTH,'batch':m.BATCH,'hidden':m.HIDDEN,
            'selection':'maximize incremental specialist calibration gain subject to individual positive damage <= .001 and combined and incremental positive damage <= .005; tie break lower harm then higher threshold/ramp; reject nonpositive gain; no old-key changes; top1 highest eligible cosine; smoothstep alpha',
            'arms':['frozen base','arithmetic mean','oracle','phase169B loss budget router','matched phase169 hard router (original 64-anchor slice)'], 'gate_scope':'every seed and each specialist; no post-result tuning; fifth retention and post-insertion specialist retention additionally required', 'torch_version':str(torch.__version__)}

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=('preregister','benchmark')); p.add_argument('--protocol',type=Path,default=ROOT/'preregistration.json'); p.add_argument('--out',type=Path,default=ROOT/'results.json'); args=p.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    frozen=json.loads(json.dumps(protocol()))
    if args.action=='preregister':
        with args.protocol.open('x') as f: json.dump(frozen,f,indent=2,sort_keys=True)
        print('preregistration sha256',m.sha(args.protocol.read_bytes())); return
    if json.loads(args.protocol.read_text())!=frozen: raise SystemExit('preregistration mismatch')
    if args.out.exists(): raise SystemExit('refusing to overwrite results')
    # Exclusive receipt per consumed seed, even if later seeds fail.
    rows=[]
    for seed in SEEDS:
        path=args.out.with_name(f'seed_{seed}.json')
        with path.open('x') as f:
            f.write('{"status":"STARTED"}\n'); f.flush()
        result=run_seed(seed,*corpus(seed)); rows.append(result)
        done=path.with_name(f'seed_{seed}_completed.json')
        with done.open('x') as f: json.dump(result,f,indent=2,allow_nan=False)
        print(seed,result['gates'],round(result['elapsed_seconds'],2),flush=True)
    counts={k:sum(r['gates'][k] for r in rows) for k in rows[0]['gates']}
    report={'protocol_sha256':m.sha(args.protocol.read_bytes()),'engineering':'PASS' if all(counts[k]==5 for k in ENGINEERING) else 'FAIL','scientific':'PASS_SYNTHETIC_ONLY' if all(v==5 for v in counts.values()) else 'FAIL','deployment':'NOT_AUTHORIZED','gate_pass_counts':counts,'seeds':rows}
    with args.out.open('x') as f: json.dump(report,f,indent=2,allow_nan=False)

if __name__=='__main__': main()
