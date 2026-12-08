"""Full parameter geometry engineering smoke test; random native-interface fixture only."""
import json
import torch
from test_residual_upcycler import Parent
from residual_upcycler import ResidualCore, verify_zero_shock, budget

def main():
    torch.set_num_threads(1);torch.manual_seed(165)
    parent=Parent(dim=1024,lower_dim=768,lower_heads=12,n_heads=16,max_seq_len=2048,untied_readout=True).eval()
    model=ResidualCore(parent,full=True,router_jitter=0.).eval()
    counts=dict(base=sum(p.numel() for p in parent.parameters()),total=sum(p.numel() for p in model.parameters()))
    diff=verify_zero_shock(parent,model,[b'a.\xff'])
    print(json.dumps(dict(fixture='random full-width native-interface model, not native checkpoint',parameters=counts,fp32_step0_max_abs_logit_diff=diff,probe_bytes=3,context=2048,analytical_vram={n:{'adamw':budget(counts['total'],n),'ideal_8bit':budget(counts['total'],n,moments_bytes=2)} for n in (384,512,1024)}),indent=2))
if __name__=='__main__':main()
