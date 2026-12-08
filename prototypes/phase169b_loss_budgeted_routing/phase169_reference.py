"""Phase 169 isolated CPU experiment. No native Nexus imports or donor model."""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from pathlib import Path
import random
import struct
import time
import torch
from torch import nn
from torch.nn import functional as F

DOMAINS = ('Code', 'Math', 'Prose', 'Structured/JSON', 'CSV-unseen', 'Anchor')
SEEDS = (16901, 16902, 16903, 16904, 16905)
LENGTH, WARM, HIDDEN, BATCH = 64, 20, 48, 24
BASE_STEPS, BANK_STEPS = 480, 100
TRAIN_N = (320, 160, 320, 320, 320, 480)
CAL_N, TEST_N = 64, 96
MAGIC = b'P169Q8\x01\x00'
# Thresholds are frozen; no result-dependent tuning.
RETENTION, DRIFT = 0.90, 0.01

def sha(data):
    return hashlib.sha256(data).hexdigest()

def tensor_bytes(t):
    return bytes(t.detach().cpu().contiguous().view(torch.uint8).flatten().tolist())

def digest_model(model):
    return sha(b''.join(k.encode() + tensor_bytes(v) for k, v in sorted(model.state_dict().items())))

def record(r, d):
    a, b, c, e = [r.randrange(1000, 99999) for _ in range(4)]
    word = r.choice(('river','stone','cloud','forest','field','light','garden','wind','shore','amber'))
    other = r.choice(('moves','holds','finds','crosses','keeps','seeks','joins','reads'))
    name = r.choice(('sum','item','count','value','total','index','result','size'))
    variants = (
        (f'def {name}_{a}(x):\n    return x + {b} * {c} - {e}\n', f'let {name}_{a} = ({b} + {c});\nif ({name}_{a} > {e}) {{ return true; }}'),
        (f'{a} + {b} = {a+b}; {c} - {e} = {c-e}; {a} * 2 = {2*a}; ', f'({a} + {b}) / 2 = {(a+b)/2}; {c} mod 7 = {c%7}; {e} + 1 = {e+1}; '),
        (f'The {word} {other} beyond mile {a}, where {b} birds circle and {c} lights glow.', f'At dawn, {word} {other} near marker {a}; the old road runs {b} steps toward {c} hills.'),
        (f'{{"{name}":{a},"id":{b},"ok":true,"next":{c},"last":{e}}}', f'{{"id":{a},"{name}":{b},"list":[{c},{e}],"ok":false}}'),
        (f'{a},{b},{word},{c},{e},true,{a+b},{b+c},{e+c}\n', f'{a};{word};{b};{c};false;{e};{a+c};{b+e};{c+e}\n'),
        (f'NOTICE {a}: Please review item {b} before opening file {c}. Ref {e}.', f'Memo {a}: We will meet at {b}. Bring the {word} notes for {c}. Ref {e}.')
    )[d]
    raw = r.choice(variants).encode('utf-8')
    # Extend short records with unique numeric metadata, not repeated padding.
    raw += f' {a}:{b}:{c}:{e} '.encode('utf-8')
    return raw[:LENGTH]

def windows(raw):
    return {raw[i:i+32] for i in range(len(raw)-31)}

def corpus(seed):
    """Reject duplicate documents and shared 32-byte windows across all splits/domains."""
    rng = random.Random(seed + 9000)
    used, seen = set(), set()
    result, manifest = {}, {}
    for split, counts in [('train', TRAIN_N), ('cal', (CAL_N,)*6), ('test', (TEST_N,)*6)]:
        for d, n in enumerate(counts):
            rows = []
            while len(rows) < n:
                raw = record(rng, d)
                w = windows(raw)
                if len(raw) != LENGTH or raw in seen or w & used:
                    continue
                seen.add(raw); used.update(w); rows.append(raw)
            result[split,d] = torch.tensor([list(x) for x in rows], dtype=torch.long)
            manifest[f'{split}/{DOMAINS[d]}'] = {'sha256':sha(b''.join(rows)), 'records':n,'bytes':n*LENGTH}
    return result, manifest

class Base(nn.Module):
    def __init__(self):
        super().__init__()
        self.emb = nn.Embedding(256, 24)
        self.mix = nn.Linear(24*5, HIDDEN)
        self.out = nn.Linear(HIDDEN, 256)

    def features(self, x):
        e = self.emb(x)
        past = [e]
        for lag in (1,2,3):
            past.append(F.pad(e, (0,0,lag,0))[:, :e.shape[1]])
        avg = e.cumsum(1) / torch.arange(1,e.shape[1]+1, device=e.device).view(1,-1,1)
        return torch.tanh(self.mix(torch.cat([*past, avg], dim=-1)))

    def forward(self, x):
        return self.out(self.features(x))

class Cartridge:
    """One fixed-shape INT8 matrix with FP32 scalar scale; immutable by convention.

    Canonical binary format, no pickle. Replay compares quantized to restored,
    not lossy FP32 to INT8. A frozen base digest binds the cartridge to its core.
    """
    def __init__(self, q, scale, core):
        if q.dtype != torch.int8 or q.shape != (256,HIDDEN) or q.device.type != 'cpu':
            raise ValueError('invalid INT8 matrix')
        if not math.isfinite(scale) or scale <= 0 or len(core) != 64:
            raise ValueError('invalid metadata')
        self.q = q.clone().contiguous(); self.scale = struct.unpack('<f',struct.pack('<f',scale))[0]
        self.core = core
        if not math.isfinite(self.scale) or self.scale <= 0:
            raise ValueError('invalid stored scale')
        bytes.fromhex(core)

    @classmethod
    def quantize(cls, w, core):
        if w.shape != (256,HIDDEN) or not torch.isfinite(w).all():
            raise ValueError('invalid FP32 weights')
        scale = max(float(w.abs().max()) / 127, 1e-12)
        return cls((w / scale).round().clamp(-127,127).to(torch.int8), scale, core)

    def weight(self):
        return self.q.float() * self.scale

    def pack(self):
        raw = MAGIC + bytes.fromhex(self.core) + struct.pack('<f',self.scale) + tensor_bytes(self.q)
        return raw + hashlib.sha256(raw).digest()

    @classmethod
    def unpack(cls, blob):
        if len(blob) != len(MAGIC)+32+4+256*HIDDEN+32 or blob[:len(MAGIC)] != MAGIC:
            raise ValueError('invalid cartridge format')
        raw, checksum = blob[:-32], blob[-32:]
        if hashlib.sha256(raw).digest() != checksum:
            raise ValueError('corrupt cartridge')
        offset = len(MAGIC)
        core = raw[offset:offset+32].hex(); offset += 32
        scale = struct.unpack('<f',raw[offset:offset+4])[0]; offset += 4
        q = torch.frombuffer(bytearray(raw[offset:]), dtype=torch.int8).clone().reshape(256,HIDDEN)
        return cls(q,scale,core)


def prefix_keys(x):
    """Only the first WARM observed bytes; no labels or future bytes at inference."""
    p = x[:, :WARM]
    hist = torch.zeros((p.shape[0],256))
    hist.scatter_add_(1,p,torch.ones_like(p,dtype=torch.float32))
    big = (p[:,:-1]*257 + p[:,1:]*31) % 512
    pairs = torch.zeros((p.shape[0],512))
    pairs.scatter_add_(1,big,torch.ones_like(big,dtype=torch.float32))
    return F.normalize(torch.cat((hist,pairs),1),dim=1)

class Router:
    """Top-1 prototype router with anchor-calibrated rejection; no bank updates."""
    def __init__(self, base):
        self.base = base; self.core = digest_model(base); self.banks = {}; self.keys = {}

    def add(self, name, cartridge, cal, anchor):
        if name in self.banks or cartridge.core != self.core or digest_model(self.base) != self.core:
            raise ValueError('duplicate or incompatible cartridge')
        key = F.normalize(prefix_keys(cal).mean(0),dim=0)
        threshold = float((prefix_keys(anchor) @ key).max())
        self.banks[name] = cartridge; self.keys[name] = (key,threshold)

    def remove(self, name):
        del self.banks[name]; del self.keys[name]

    def select(self, x):
        if x.shape[1] < WARM or not self.keys:
            return torch.full((x.shape[0],), -1, dtype=torch.long)
        p = prefix_keys(x)
        scores = torch.stack([p @ k for k,t in self.keys.values()],1)
        thresholds = torch.tensor([t for k,t in self.keys.values()])
        scores = scores.masked_fill(scores <= thresholds, -torch.inf)
        best, idx = scores.max(1)
        return torch.where(torch.isfinite(best), idx, -1)

    def logits(self,x):
        h = self.base.features(x); logits = self.base.out(h)
        if x.shape[1] < WARM or not self.banks:
            return logits
        selected = self.select(x)
        # Avoid any cross-row dependence and avoid 0 * non-finite values.
        for i, bank in enumerate(self.banks.values()):
            mask = selected == i
            w = bank.weight()
            for row in mask.nonzero(as_tuple=True)[0].tolist():
                logits[row,WARM-1:] += F.linear(h[row,WARM-1:],w)
        return logits


def train_base(data, gen):
    base = Base(); opt = torch.optim.AdamW(base.parameters(),lr=.006)
    # 1/24 math samples per step, no fifth-domain exposure.
    exposure = [0]*6
    for _ in range(BASE_STEPS):
        rows=[]
        for d,n in enumerate((5,1,5,5,0,8)):
            if n:
                t=data['train',d]; rows.append(t[torch.randint(len(t),(n,),generator=gen)]); exposure[d]+=n*LENGTH
        batch=torch.cat(rows); opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(base(batch[:,:-1]).flatten(0,1),batch[:,1:].flatten()); loss.backward(); opt.step()
    base.eval().requires_grad_(False)
    return base, exposure


def train_bank(base, data, gen):
    bank = nn.Linear(HIDDEN,256,bias=False); nn.init.zeros_(bank.weight)
    with torch.no_grad():
        h=base.features(data[:,:-1]); z=base.out(h)
        assert torch.count_nonzero(bank(h)) == 0
    y=data[:,1:]; opt=torch.optim.AdamW(bank.parameters(),lr=.025,weight_decay=.01)
    for _ in range(BANK_STEPS):
        ix=torch.randint(len(data),(BATCH,),generator=gen); opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy((z[ix,WARM-1:]+bank(h[ix,WARM-1:])).flatten(0,1),y[ix,WARM-1:].flatten())
        loss.backward(); opt.step()
    return Cartridge.quantize(bank.weight.detach(), digest_model(base))

@torch.no_grad()
def fixed_logits(base,x,weight=None):
    h=base.features(x); z=base.out(h)
    if weight is not None:
        z[:,WARM-1:] += F.linear(h[:,WARM-1:],weight)
    return z

def bpb(z,y):
    return float(F.cross_entropy(z.double().flatten(0,1),y.flatten(),reduction='mean')/math.log(2))

def maxdiff(a,b):
    return float((a-b).abs().max())

@torch.no_grad()
def prefix100(router,gen):
    # Same-shaped pairs isolate causality from floating-point kernel shape changes.
    # Include 100 pairs before/after routing boundary and compare every prefix logit.
    x=torch.randint(0,256,(100,LENGTH-1),generator=gen)
    lengths=torch.randint(1,LENGTH-1,(100,),generator=gen)
    mask=torch.arange(LENGTH-1)[None,:] < lengths[:,None]
    y=torch.where(mask,x,torch.randint(0,256,x.shape,generator=gen))
    return maxdiff(router.logits(x)[mask],router.logits(y)[mask])

@torch.no_grad()
def document_prefix100(router,data,gen):
    x=torch.cat([data['test',d][:20,:-1] for d in range(5)],0)
    lengths=torch.randint(1,LENGTH-1,(100,),generator=gen)
    mask=torch.arange(LENGTH-1)[None,:] < lengths[:,None]
    y=torch.where(mask,x,torch.randint(0,256,x.shape,generator=gen))
    return maxdiff(router.logits(x)[mask],router.logits(y)[mask])


def run_seed(seed, data, manifest):
    torch.manual_seed(seed); gen=torch.Generator().manual_seed(seed+11)
    start=time.perf_counter(); base,exposure=train_base(data,gen); core=digest_model(base)
    router=Router(base); banks=[]; original=[]; max_replay=0.; mutation=False
    for d in range(5):
        bank=train_bank(base,data['train',d],torch.Generator().manual_seed(seed*10+d))
        assert digest_model(base)==core
        assert all(b.pack()==raw for b,raw in zip(banks,original))
        raw=bank.pack(); restored=Cartridge.unpack(raw)
        # Actual disk save/load (temp file), plus canonical bytes and logits.
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'bank.p169'; p.write_bytes(raw); restored=Cartridge.unpack(p.read_bytes())
        x=data['test',d][:8,:-1]
        max_replay=max(max_replay,maxdiff(fixed_logits(base,x,bank.weight()),fixed_logits(base,x,restored.weight())))
        mutation |= raw != restored.pack(); banks.append(restored); original.append(raw)
        exposure[d]+=BANK_STEPS*BATCH*LENGTH
    assert digest_model(base)==core
    for d in range(4): router.add(DOMAINS[d],banks[d],data['cal',d],data['cal',5])
    mean=torch.stack([b.weight() for b in banks[:4]]).mean(0)
    rows={}; old_logits={}; keys_before={k:(v[0].clone(),v[1]) for k,v in router.keys.items()}
    with torch.no_grad():
        for d in (*range(4),5):
            x,y=data['test',d][:,:-1],data['test',d][:,1:]
            z=router.logits(x); old_logits[d]=z.clone()
            expected=d if d<4 else -1
            rows[d]={'base':bpb(fixed_logits(base,x),y),'mean_merge':bpb(fixed_logits(base,x,mean),y),
                     'oracle':bpb(fixed_logits(base,x,banks[d].weight() if d<4 else None),y),
                     'modular':bpb(z,y),'routing_accuracy':float((router.select(x)==expected).float().mean())}
        prefix=max(prefix100(router,gen),document_prefix100(router,data,gen))
        # Fifth is independently trained, then attached without retraining existing banks/router keys.
        router.add(DOMAINS[4],banks[4],data['cal',4],data['cal',5])
        prefix=max(prefix,prefix100(router,gen),document_prefix100(router,data,gen))
        for d in (*range(4),5):
            x,y=data['test',d][:,:-1],data['test',d][:,1:]
            rows[d]['after_fifth']=bpb(router.logits(x),y)
            rows[d]['swap_drift']=rows[d]['after_fifth']-rows[d]['modular']
        x,y=data['test',4][:,:-1],data['test',4][:,1:]
        fifth={'base':bpb(fixed_logits(base,x),y),'oracle':bpb(fixed_logits(base,x,banks[4].weight()),y),
               'modular':bpb(router.logits(x),y),'routing_accuracy':float((router.select(x)==4).float().mean())}
        router.remove(DOMAINS[4]); remove_diff=max(maxdiff(router.logits(data['test',d][:,:-1]),z) for d,z in old_logits.items())
    cross_bank=0. if all(b.pack()==raw for b,raw in zip(banks,original)) else 1.
    base_mutation=0. if digest_model(base)==core else 1.
    keys_unchanged=all(torch.equal(router.keys[k][0],v[0]) and router.keys[k][1]==v[1] for k,v in keys_before.items())
    for d in range(4):
        row=rows[d]; gain=row['base']-row['oracle']; row['oracle_gain']=gain
        row['retention']=(row['base']-row['modular'])/gain if gain>0 else None
        row['interference']=row['modular']-row['oracle']
    math_share=exposure[1]/sum(exposure)
    math_share_before_fifth=exposure[1]/(sum(exposure)-exposure[4])
    gates={'base_immutable':base_mutation==0,'bank_immutable':cross_bank==0,'int8_replay':max_replay==0 and not mutation,
           'prefix100':prefix==0,'remove_replay':remove_diff==0,'keys_immutable':keys_unchanged,'math_exposure_cap':math_share<=.15 and math_share_before_fifth<=.15,
           'oracle_gain_positive':all(rows[d]['oracle_gain']>0 for d in range(4)),
           'retention':all(rows[d]['retention'] is not None and rows[d]['retention']>=RETENTION for d in range(4)),
           'beats_mean':all(rows[d]['modular']<rows[d]['mean_merge'] for d in range(4)),
           'interference':all(rows[d]['interference']<=DRIFT for d in range(4)),
           'anchor':rows[5]['modular']-rows[5]['base']<=DRIFT and rows[5]['after_fifth']-rows[5]['base']<=DRIFT,
           'swap_drift':all(rows[d]['swap_drift']<=DRIFT for d in (*range(4),5))}
    return {'seed':seed,'domains':{DOMAINS[d]:r for d,r in rows.items()},'fifth':fifth,'gates':gates,
            'prefix100':prefix,'prefix_pairs':400,'base_mutation':base_mutation,'cross_bank_mutation':cross_bank,
            'int8_logit_diff':max_replay,'remove_logit_diff':remove_diff,'donor_forward_calls':0,'base_sha256':core,
            'bank_sha256':[sha(raw) for raw in original],'cartridge_bytes':len(original[0]),'math_training_byte_share':math_share,
            'math_training_byte_share_before_fifth':math_share_before_fifth,'training_byte_exposure':exposure,'base_parameters':sum(p.numel() for p in base.parameters()),
            'bank_parameters':256*HIDDEN,'corpus':manifest,'elapsed_seconds':time.perf_counter()-start}

ENGINEERING=('base_immutable','bank_immutable','int8_replay','prefix100','remove_replay','keys_immutable','math_exposure_cap')

def protocol():
    return {'phase':169,'source_sha256':sha(Path(__file__).read_bytes()),'test_sha256':sha(Path(__file__).with_name('test_modular_cartridges.py').read_bytes()),'seeds':list(SEEDS),'length':LENGTH,'warm':WARM,
            'base_steps':BASE_STEPS,'bank_steps':BANK_STEPS,'batch':BATCH,'hidden':HIDDEN,'retention_min':RETENTION,'drift_max':DRIFT,
            'arms':['frozen pooled base','arithmetic mean of four dequantized residuals','domain oracle','causal prototype top1 with abstention'],
            'gate_scope':'each specialist independently; all gates all five seeds; no post-result tuning',
            'corpora':{str(s):corpus(s)[1] for s in SEEDS},'torch_version':str(torch.__version__),
            'base_repo_reference':'819d3671ca0617ea221cc53f400308496174f01b (AGENTS.md only; not model baseline)'}

def main():
    p=argparse.ArgumentParser(); p.add_argument('action',choices=('preregister','benchmark')); p.add_argument('--protocol',type=Path,default=Path('preregistration.json')); p.add_argument('--out',type=Path,default=Path('results.json')); args=p.parse_args()
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    current=protocol()
    if args.action=='preregister':
        with args.protocol.open('x',encoding='utf8') as f: json.dump(current,f,indent=2,sort_keys=True)
        print('preregistered',sha(args.protocol.read_bytes())); return
    if json.loads(args.protocol.read_text())!=current: raise SystemExit('preregistration mismatch')
    if args.out.exists(): raise SystemExit('refuse to overwrite result')
    results=[]
    for seed in SEEDS:
        data,manifest=corpus(seed); r=run_seed(seed,data,manifest); results.append(r)
        print(seed, r['gates'],round(r['elapsed_seconds'],2),flush=True)
    counts={k:sum(r['gates'][k] for r in results) for k in results[0]['gates']}
    report={'protocol_sha256':sha(args.protocol.read_bytes()),'engineering':'PASS' if all(counts[k]==5 for k in ENGINEERING) else 'FAIL',
            'scientific':'PASS_SYNTHETIC_ONLY' if all(v==5 for v in counts.values()) else 'FAIL','deployment':'NOT_AUTHORIZED',
            'gate_pass_counts':counts,'seeds':results}
    with args.out.open('x',encoding='utf8') as f: json.dump(report,f,indent=2,allow_nan=False)

if __name__=='__main__': main()
