import json
import math
from pathlib import Path
import struct

import pytest
import torch

import build_offline_distill_cache as b


class SmallTeacher:
    """Independent tiny ambiguous, history-dependent fixture."""
    def __init__(self, raw):
        v = sorted(set(bytes([x]) for x in raw))
        self.vocabulary = dict(enumerate(v + [raw[:2], raw[:2], raw[:3]]))
        self.forward_calls = 0
        self.provenance = {'teacher': 'small', 'policy': b.POLICY}

    def logits(self, h):
        self.forward_calls += 1
        return torch.tensor([((i+1)*7 + sum((j+1)*(x+1) for j,x in enumerate(h))) % 13 / 4 for i in self.vocabulary], dtype=torch.float64)


def oracle_prefix(teacher, raw, history=()):
    # Independent recursive enumeration of every compatible emitted-token sequence;
    # final token may extend past the queried prefix. No trie/state filter calls.
    if not raw:
        return 1.
    p = teacher.logits(history).softmax(0).tolist()
    terms = []
    for i, token in teacher.vocabulary.items():
        if token.startswith(raw):
            terms.append(p[i])
        elif raw.startswith(token):
            terms.append(p[i]*oracle_prefix(teacher, raw[len(token):], history+(i,)))
    return math.fsum(terms)


@pytest.mark.parametrize('raw', [b'abc', b'x=1\n', '中文'.encode(), '🙂'.encode()])
def test_exact_stream_and_token_chain(raw):
    t = SmallTeacher(raw)
    trie = b.BPEByteTrie(t.vocabulary)
    z = t.logits(())
    for i, expected in enumerate(z.softmax(0)):
        assert trie.token_likelihood(z, i) == pytest.approx(float(expected), abs=1e-12)
    rows = list(trie.rows(raw,t))
    prod = 1.
    for j, (actual, row) in enumerate(zip(raw,rows)):
        prod *= float(row[actual])
        assert float(row.sum()) == pytest.approx(1., abs=1e-12)
        assert prod == pytest.approx(oracle_prefix(t,raw[:j+1]), rel=1e-10, abs=1e-12)
        # Compare every possible next byte, including unsupported alternatives.
        for byte in set(raw) | {0,255}:
            assert float(row[byte]) == pytest.approx(oracle_prefix(t,raw[:j]+bytes([byte]))/oracle_prefix(t,raw[:j]), abs=1e-12)


def test_prefix_and_state_cap():
    t=b.MockBPETeacher(); trie=b.BPEByteTrie(t.vocabulary)
    a=list(trie.rows(b'abcx',t)); c=list(trie.rows(b'abcy',t))
    assert all(torch.equal(x,y) for x,y in zip(a,c)) # next-byte row before differing observed byte
    with pytest.raises(RuntimeError, match='state cap'):
        list(trie.rows(b'ab',t,max_states=1))
    with pytest.raises(RuntimeError, match='call budget'):
        list(trie.rows(b'ab',t,max_calls=1))


def fixture(root, payloads=None, eval_data=None):
    root.mkdir(parents=True,exist_ok=True)
    payloads=payloads or [b'P'*9,b'C'*9,b'I'*9,b'M'*3,b'S'*9]
    entries=[]
    for i,(domain,data) in enumerate(zip(b.DOMAINS,payloads)):
        name=f'd{i}.txt'; (root/name).write_bytes(data); entries.append({'path':name,'domain':domain})
    (root/'train.json').write_text(json.dumps(entries))
    (root/'held.txt').write_bytes(eval_data or b'Z'*64)
    (root/'eval.json').write_text(json.dumps([{'path':'held.txt'}]))
    return root/'train.json',root/'eval.json'


def plan(root, **kwargs):
    a,c=fixture(root,**kwargs); return b.corpus_plan(a,c,1000,128)


def test_math_byte_cap_and_utf8(tmp_path):
    p=plan(tmp_path/'ok',payloads=[b'P'*5,b'C'*5,b'I'*5,'中'.encode(),b'S'*5])
    assert p[2]['math_bytes']==3 and p[2]['math_share']<.15
    with pytest.raises(ValueError,match='math byte share'):
        plan(tmp_path/'bad',payloads=[b'P'*5,b'C'*5,b'I'*5,'中文'.encode(),b'S'*5])
    # Exactly 15%, accepted.
    p=plan(tmp_path/'edge',payloads=[b'P'*4,b'C'*4,b'I'*4,b'M'*3,b'S'*5])
    assert p[2]['math_share']==.15


@pytest.mark.parametrize('cross',[False,True])
def test_overlap_firewall(tmp_path,cross):
    needle=b'0123456789abcdefghijklmnopqrstuv'
    payloads=[needle[:16],needle[16:],b'I'*20,b'M',b'S'*20] if cross else [needle,b'C'*20,b'I'*20,b'M',b'S'*20]
    with pytest.raises(ValueError,match='32-byte overlap'):
        plan(tmp_path,payloads=payloads,eval_data=b'!'+needle+b'?')


def test_eval_cross_file_overlap(tmp_path):
    a,c=fixture(tmp_path, payloads=[b'X'*32,b'C'*20,b'I'*20,b'M',b'S'*20])
    (tmp_path/'held.txt').write_bytes(b'X'*16)
    (tmp_path/'held2.txt').write_bytes(b'X'*16)
    c.write_text(json.dumps([{'path':'held.txt'},{'path':'held2.txt'}]))
    with pytest.raises(ValueError,match='32-byte overlap'):
        b.corpus_plan(a,c,1000,128)


def test_bytelevel_mapping():
    inverse=b.bytelevel_inverse(); forward={v:k for k,v in inverse.items()}
    assert len(inverse)==256
    raw=[b' ',b'\xf0\x9f',b'\x99\x82',b'\xff']
    vocab={''.join(forward[x] for x in v):i for i,v in enumerate(raw)}
    obj={'model':{'type':'BPE','vocab':vocab},'decoder':{'type':'ByteLevel'},'added_tokens':[]}
    assert b.bytelevel_vocab(obj,set())==dict(enumerate(raw))
    obj['decoder']['type']='Metaspace'
    with pytest.raises(ValueError,match='unsupported tokenizer'):
        b.bytelevel_vocab(obj,set())


def test_resume_reader_and_hashes(tmp_path,monkeypatch):
    p=plan(tmp_path/'data'); out=tmp_path/'cache'; clean=tmp_path/'clean'
    class Interrupted(b.MockBPETeacher):
        def logits(self,h):
            if self.forward_calls==12:
                raise RuntimeError('interruption')
            return super().logits(h)
    with pytest.raises(RuntimeError,match='interruption'):
        b.build_cache(out,p,Interrupted(),shard_rows=9)
    progress=json.loads((out/'progress.json').read_bytes())
    assert len(progress['shards'])==1 and not (out/'manifest.json').exists()
    first=(out/'shard_0000.bin').read_bytes()
    t=b.MockBPETeacher(); m=b.build_cache(out,p,t,shard_rows=9,resume=True)
    full=b.build_cache(clean,p,b.MockBPETeacher(),shard_rows=9)
    assert m==full and (out/'manifest.json').read_bytes()==(clean/'manifest.json').read_bytes()
    assert first==(out/'shard_0000.bin').read_bytes()
    assert t.forward_calls < full['offline_forward_calls']
    for s in m['shards']:
        assert b.file_sha(out/s['name'])==s['sha256']
        assert (out/s['name']).read_bytes()==(clean/s['name']).read_bytes()
    pin=b.file_sha(out/'manifest.json')
    calls=t.forward_calls
    # Teacher construction or forward must never happen in student reads.
    def forbidden(*a,**k): raise AssertionError('teacher touched')
    monkeypatch.setattr(b.MockBPETeacher,'logits',forbidden)
    monkeypatch.setattr(b.HuggingFaceCausalTeacher,'__init__',forbidden)
    r=b.StudentCacheReader(out,expected_manifest_sha256=pin)
    for i, path in enumerate(p[1]):
        data=path.read_bytes(); batch=r.read_document(i,data)
        assert batch.ids.shape==(len(data),8) and batch.ids.dtype==torch.uint8
        assert batch.probabilities.dtype==torch.float16 and batch.tail_mass.dtype==torch.float32
        assert torch.allclose(batch.probabilities.float().sum(-1)+batch.tail_mass,torch.ones(len(data)),atol=5e-4)
        assert torch.equal(r.read_document(i,data,start=1,length=1).ids,batch.ids[1:2])
        with pytest.raises(ValueError,match='alignment'):
            r.read_document(i,b'?'*len(data))
    assert r.donor_forward_calls==0 and t.forward_calls==calls
    assert m['payload_bytes']==m['count']*28
    with pytest.raises(ValueError,match='manifest digest'):
        b.StudentCacheReader(out,expected_manifest_sha256='0'*64)
    with (out/'shard_0000.bin').open('r+b') as f:
        f.write(bytes([first[0]^1]))
    with pytest.raises(ValueError,match='custody'):
        b.StudentCacheReader(out,expected_manifest_sha256=pin)
    with pytest.raises(ValueError,match='custody'):
        b.build_cache(out,p,t,shard_rows=9,resume=True)


def test_resume_pin_and_complete_no_calls(tmp_path):
    p=plan(tmp_path/'data'); out=tmp_path/'cache'
    b.build_cache(out,p,b.MockBPETeacher(),shard_rows=9)
    t=b.MockBPETeacher(); b.build_cache(out,p,t,shard_rows=9,resume=True)
    assert t.forward_calls==0
    with pytest.raises(ValueError,match='resume input'):
        b.build_cache(out,p,t,shard_rows=10,resume=True)


def test_top_k_tail_and_ties():
    row=torch.full((256,),1/256,dtype=torch.float64)
    vals=b.record(8).unpack(b.pack_row(row))
    assert vals[:8]==tuple(range(8))
    assert vals[8:16]==(1/256,)*8
    assert vals[-1]==248/256
    assert b.record(8).size==28


def test_cli_preflight_before_teacher(tmp_path,monkeypatch,capsys):
    a,c=fixture(tmp_path/'bad',payloads=[b'A',b'B',b'C',b'M'*10,b'D'])
    def forbidden(*args,**kwargs): raise AssertionError('teacher touched')
    with monkeypatch.context() as mp:
        mp.setattr(b,'MockBPETeacher',forbidden)
        with pytest.raises(ValueError,match='math byte share'):
            b.main(['--train-manifest',str(a),'--eval-manifest',str(c),'--out',str(tmp_path/'badcache'),'--mock'])
    a,c=fixture(tmp_path/'good')
    out=tmp_path/'goodcache'
    b.main(['--train-manifest',str(a),'--eval-manifest',str(c),'--out',str(out),'--mock','--max-bytes','39'])
    receipt=json.loads(capsys.readouterr().out)
    assert receipt['count']==39 and receipt['payload_bytes_per_byte']==28
    assert receipt['total_storage_bytes']==sum(x.stat().st_size for x in out.iterdir())
    assert receipt['manifest_sha256']==b.file_sha(out/'manifest.json')


def test_invalid_logits_and_underflow():
    trie=b.BPEByteTrie({0:b'a',1:b'b'})
    with pytest.raises(ValueError,match='invalid teacher logits'):
        trie.probabilities([float('nan'),0])
    with pytest.raises(ValueError,match='underflow'):
        trie.probabilities([-10000,0])


def test_bytelevel_added_tokens():
    obj={'model':{'type':'BPE','vocab':{'a':0}},'decoder':{'type':'ByteLevel'},
         'added_tokens':[{'id':1,'content':'<tool_call>'},{'id':2,'content':'<bos>'}]}
    assert b.bytelevel_vocab(obj,{2})=={0:b'a',1:b'<tool_call>'}
    obj['added_tokens'][0]['content']='🙂'
    with pytest.raises(ValueError,match='unsupported non-special'):
        b.bytelevel_vocab(obj,{2})


def test_preflight_only_and_byte_limit(tmp_path,monkeypatch,capsys):
    a,c=fixture(tmp_path,payloads=[b'P'*9,b'C'*9,b'I'*9,b'M'*3,'🙂'.encode()*4])
    def forbidden(*args,**kwargs): raise AssertionError('teacher touched')
    monkeypatch.setattr(b,'HuggingFaceCausalTeacher',forbidden)
    out=tmp_path/'out'
    b.main(['--train-manifest',str(a),'--eval-manifest',str(c),'--out',str(out),'--teacher-dir','unused','--max-bytes','35','--preflight-only'])
    receipt=json.loads(capsys.readouterr().out)
    assert receipt['count']==34 and receipt['planned_payload_bytes']==34*28 and not out.exists()


def test_unjournaled_shard_recovery(tmp_path):
    p=plan(tmp_path/'data'); out=tmp_path/'cache'
    class Crash(b.MockBPETeacher):
        def logits(self,h): raise RuntimeError('crash')
    with pytest.raises(RuntimeError,match='crash'):
        b.build_cache(out,p,Crash(),shard_rows=9)
    (out/'shard_0000.bin').write_bytes(b'invalid unjournaled shard')
    m=b.build_cache(out,p,b.MockBPETeacher(),shard_rows=9,resume=True)
    assert (out/'shard_0000.bin').stat().st_size==m['shards'][0]['bytes']
    assert not list(out.glob('*.part'))


@pytest.mark.parametrize('raw', [b'abc', b'x=1\n', '中文'.encode(), '🙂'.encode()])
def test_prefix_free_byte_product_is_token_probability(raw):
    other=bytes([0 if raw[0] else 1])
    class T:
        vocabulary={0:raw,1:other}
        forward_calls=0
        def logits(self,h):
            self.forward_calls+=1
            return torch.tensor([.8,-.4],dtype=torch.float64)
    t=T(); trie=b.BPEByteTrie(t.vocabulary)
    rows=list(trie.rows(raw,t))
    assert math.prod(float(r[x]) for r,x in zip(rows,raw))==pytest.approx(float(t.logits(()).softmax(0)[0]),abs=1e-12)
