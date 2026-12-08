"""Frozen five-seed synthetic router engineering probe, not language training."""
import json
import time
import torch
from test_residual_upcycler import Parent
from residual_upcycler import ResidualCore

def main():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    results=[]
    for seed in range(16501,16506):
        torch.manual_seed(seed)
        m=ResidualCore(Parent(),full=False,seed=seed,router_jitter=.001).train()
        opt=m.optimizer(lr=.001)
        rng=torch.Generator().manual_seed(seed ^ 0x165)
        counts=torch.zeros((12,8),dtype=torch.long);losses=[];start=time.monotonic()
        for step in range(50):
            seq=torch.randint(0,256,(8,17),generator=rng);ids=seq[:,:-1];targets=seq[:,1:]
            opt.zero_grad(set_to_none=True);loss,c=m.loss(ids,targets)
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            loss.backward();opt.step();losses.append(float(loss.detach()))
            if step>=40:counts+=c
        fractions=counts.float()/counts.sum(1,keepdim=True)
        row=dict(seed=seed,steps=50,minimum=float(fractions.min()),maximum=float(fractions.max()),counts=counts.tolist(),finite_loss=True,first_loss=losses[0],last_loss=losses[-1],seconds=time.monotonic()-start,passed=bool((fractions>0).all() and (fractions<=.25).all()))
        results.append(row);print(json.dumps(row),flush=True)
    print(json.dumps(dict(seeds_passed=sum(x['passed'] for x in results),seeds_total=5,scientific_gain_verified=False),indent=2))
    return 0 if all(x['passed'] for x in results) else 1

if __name__=='__main__':raise SystemExit(main())
