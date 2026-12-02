"""Frozen MTP CPU comparison."""
import inspect
import json
import sys
import subprocess
import tempfile
from pathlib import Path
from statistics import median
from time import perf_counter
from io import BytesIO
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import torch
from benchmarks import gate17_gpu_scaling_harness as s
from benchmarks import phase48_muon_optimizer as prior
from nexus_expanse import mtp
from nexus_expanse.donor_assimilation import forbid_donor_forward
BASE="42d673ee8e49f1742caca3d78bbe8f7e5b4668a7"
SEEDS=range(6301,6306)

def arm(seed,train,held,horizon):
    g=s.Geometry(seed,64,64,1,96,4,24)
    model=s.model_for(g,"causal_attention_skill",torch.device("cpu"))
    mtp.attach(model,horizon,.25)
    optimizer=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.01)
    times=[];losses=[]
    for i in range(96):
        batch,keep,_=s.make_batch(s.training_rows(train,g,i),64,"cpu")
        optimizer.zero_grad(set_to_none=True)
        start=perf_counter()
        loss=s.update(model,optimizer,s.loss_for(model,batch,keep,"fp32",torch.device("cpu")))
        times.append(perf_counter()-start);losses.append(loss)
        if i==47: midpoint=prior.save_state(model,optimizer)
    final=prior.save_state(model,optimizer)
    checkpoint=torch.load(BytesIO(midpoint),weights_only=True)
    model.load_state_dict(checkpoint["model"]);optimizer.load_state_dict(checkpoint["optimizer"])
    torch.set_rng_state(checkpoint["rng"])
    tail=[]
    for i in range(48,96):
        batch,keep,_=s.make_batch(s.training_rows(train,g,i),64,"cpu")
        optimizer.zero_grad(set_to_none=True)
        tail.append(s.update(model,optimizer,s.loss_for(model,batch,keep,"fp32",torch.device("cpu"))))
    exact=tail==losses[48:] and prior.save_state(model,optimizer)==final
    if horizon>1: del model.mtp_heads
    params=sum(p.numel() for p in model.parameters())
    bpb=prior.validation(model,g,held)["bpb"]
    replay=prior.int8_replay(model,train,seed)
    return dict(bpb=bpb,params=params,seconds=median(times[8:]),resume=exact,replay=replay)

def main():
    assert prior.git(ROOT,"rev-parse","HEAD^^^")==BASE
    assert not prior.git(ROOT,"status","--porcelain")
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    rows=[]
    with tempfile.TemporaryDirectory() as tmp:
        for seed in SEEDS:
            train,held,_,dropped=prior.read_corpus(Path(tmp)/str(seed),seed)
            with forbid_donor_forward() as guard:
                a=arm(seed,train,held,1); b=arm(seed,train,held,4)
            ratio=b["seconds"]/a["seconds"]
            engineering=all(x["resume"] and x["replay"]["exact"] for x in (a,b)) and a["params"]==b["params"] and guard.donor_forward_calls==0
            row=dict(seed=seed,baseline=a,mtp=b,time_ratio=ratio,engineering=engineering,passed=engineering and b["bpb"]<a["bpb"] and ratio<=1.1,dropped=dropped)
            rows.append(row)
            print(seed,row["passed"],ratio,file=sys.stderr,flush=True)
    prefix=json.loads(subprocess.check_output([sys.executable,"benchmarks/prefix_causality_dev.py"],cwd=ROOT))
    prior.BASE=BASE
    parity={}
    for optimizer in ("adamw", "muon"):
        source=inspect.getsource(prior.flag_off_parity)
        source=source.replace('["--optimizer", "adamw"]', '["--mtp-horizon", "1"]')
        source=source.replace('"--snapshot-quant", "int8",', '"--optimizer", "' + optimizer + '", "--snapshot-quant", "int8",')
        namespace=dict(prior.__dict__)
        exec(source, namespace)
        parity[optimizer]=namespace["flag_off_parity"](Path(sys.argv[1]).resolve())
    with open(sys.argv[2],"wb") as log:
        tests=subprocess.run(["pytest","-q"],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
    engineering=all(r["engineering"] for r in rows) and prefix["max_diff"]==0 and not prefix["fails"] and all(x["exact"] for arm in parity.values() for x in arm.values()) and tests.returncode==0
    print(json.dumps(dict(source_sha=prior.git(ROOT,"rev-parse","HEAD"),baseline_sha=BASE,seeds=rows,prefix=prefix,parity=parity,pytest=Path(sys.argv[2]).read_text().splitlines()[-1],engineering=engineering,scientific_gate="PASS" if engineering and sum(r["passed"] for r in rows)>=4 else "NO_GO",deployment="DEV_ONLY"),indent=2))
if __name__=="__main__":main()
