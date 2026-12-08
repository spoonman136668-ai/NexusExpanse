"""Custody-only seed replacement. Does not modify frozen protocol or experiment code."""
import json, hashlib, os, platform
from pathlib import Path
import torch
import loss_budgeted_router as b
import phase169_reference as m

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(p, obj):
    with Path(p).open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False); f.write('\n'); f.flush(); os.fsync(f.fileno())

def main():
    s=16916
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    old=json.loads(Path('preregistration.json').read_text()); assert old==json.loads(json.dumps(b.protocol()))
    partial=json.loads(Path('partial_results.json').read_text()); assert partial['protocol_sha256']==sha('preregistration.json')
    assert partial['completed_seeds']==[16911,16913,16914,16915] and partial['interrupted_seeds']==[16912]
    assert json.loads(Path('seed_16912.json').read_text())=={'status':'STARTED'} and not Path('seed_16912_completed.json').exists()
    assert all(json.loads(Path(f'seed_{r["seed"]}_completed.json').read_text())==r for r in partial['seeds'])
    assert not any(Path('.').glob(f'seed_{s}*'))
    data, anchor, manifest=b.corpus(s)
    write('replacement_protocol.json',{'phase':'169B','original_protocol_sha256':sha('preregistration.json'),'original_partial_results_sha256':sha('partial_results.json'),'interrupted_receipt_sha256':sha('seed_16912.json'),'original_archive_sha256':sha('/mnt/data/phase169b_loss_budgeted_routing.zip'),'replacement_seed':s,'replaces_interrupted_seed':16912,'effective_seeds':[16911,16913,16914,16915,s],'change':'seed substitution only; no changes to experiment source, metrics, budgets, or gate thresholds','corpus':manifest,'source_sha256':old['source_sha256'],'torch_version':str(torch.__version__),'platform':platform.platform(),'wrapper_sha256':sha(__file__)})
    write(f'seed_{s}.json',{'status':'STARTED','replacement_protocol_sha256':sha('replacement_protocol.json')})
    print('STARTED',s,'protocol',sha('replacement_protocol.json'),flush=True)
    result=b.run_seed(s,data,anchor,manifest)
    write(f'seed_{s}_completed.json',result)
    print('COMPLETED',s,result['gates'],result['elapsed_seconds'],flush=True)

if __name__=='__main__': main()
