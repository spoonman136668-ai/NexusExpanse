"""Owner-run memory gate only; no data downloads, no output weights, no automatic dispatch.

Run each sequence/optimizer in its own fresh authorized process. Synthetic
bytes qualify allocator use, not language quality. A caller-approved real
checkpoint and source SHA are mandatory.
"""
import argparse
import json
import time
import torch
from residual_upcycler import load_native,budget

def main():
    from nexus_expanse.donor_assimilation import forbid_donor_forward
    p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('--source-sha256',required=True);p.add_argument('--seq',type=int,choices=[384,512,1024],required=True);p.add_argument('--owner-authorized',action='store_true')
    a=p.parse_args()
    if not a.owner_authorized: p.error('authorized local owner execution required')
    if not torch.cuda.is_available(): p.error('CUDA unavailable')
    torch.set_num_threads(1);torch.manual_seed(165)
    device=torch.device('cuda:0');props=torch.cuda.get_device_properties(device)
    with forbid_donor_forward() as guard:
        src,m=load_native(a.source,sha256=a.source_sha256,router_jitter=.001);del src
        if m.context<a.seq:raise ValueError('native position table too short')
        m=m.to(device).train();m.grad_checkpoint=True
        # foreach=False avoids large all-parameter temporary tensor lists.
        opt=m.optimizer(lr=.001,factory=lambda ps,lr:torch.optim.AdamW(ps,lr=lr,foreach=False))
        rng=torch.Generator().manual_seed(165);peaks=[];times=[]
        # All structural bytes produce worst-case boundary count; fixed random
        # labels are synthetic and not a scored language-training corpus.
        delim=torch.tensor(sorted(b' \n\t\r.,;:()[]{}=+-*/<>'),dtype=torch.long)
        for i in range(8):
            row=delim[torch.randint(0,len(delim),(1,a.seq+1),generator=rng)].to(device)
            opt.zero_grad(set_to_none=True);torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats(device);t=time.monotonic()
            with torch.autocast('cuda',dtype=torch.bfloat16):loss,_=m.loss(row[:,:-1],row[:,1:])
            if not torch.isfinite(loss):raise RuntimeError('nonfinite loss')
            loss.backward();opt.step();torch.cuda.synchronize()
            if i>=3:
                peaks.append(dict(allocated=torch.cuda.max_memory_allocated(device),reserved=torch.cuda.max_memory_reserved(device)));times.append(time.monotonic()-t)
        count=sum(x.numel() for x in m.parameters());allocated=max(x['allocated'] for x in peaks)/2**20;reserved=max(x['reserved'] for x in peaks)/2**20
        result=dict(device=props.name,device_bytes=props.total_memory,torch=torch.__version__,seq=a.seq,source_sha256=a.source_sha256,parameters=count,checkpointed=True,optimizer='AdamW foreach=False',allocated_mib=allocated,reserved_mib=reserved,steps=peaks,seconds=times,donor_forward_calls=guard.donor_forward_calls,estimate=budget(count,a.seq),passed=allocated<9728 and reserved<9728,hard_cap=allocated<10240 and reserved<10240)
        print(json.dumps(result,indent=2));return 0 if result['passed'] else 1
if __name__=='__main__':raise SystemExit(main())
