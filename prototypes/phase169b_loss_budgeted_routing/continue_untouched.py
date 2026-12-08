"""Run only untouched preregistered seeds; never replay started seeds."""
import json,sys,torch
from pathlib import Path
import loss_budgeted_router as b
s=int(sys.argv[1]); assert s in b.SEEDS
torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
assert json.loads(Path('preregistration.json').read_text())==json.loads(json.dumps(b.protocol()))
assert not Path(f'seed_{s}_completed.json').exists()
with Path(f'seed_{s}.json').open('x') as f: f.write('{"status":"STARTED"}\n')
r=b.run_seed(s,*b.corpus(s))
with Path(f'seed_{s}_completed.json').open('x') as f: json.dump(r,f,indent=2,allow_nan=False)
print(s,r['gates'],r['elapsed_seconds'],flush=True)
