"""Stdlib unittest cases discoverable by pytest; no third-party test imports."""
import ast
import hashlib
import inspect
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import build_sft_pack as b


# Verbatim inspected source functions (not mocked loader behavior):
# f2be574d721b4e677d3d2fe2eeaa585c3e0ef032
# scripts/prepare_reasoning_curriculum.py:41-42
# benchmarks/gate17_gpu_scaling_harness.py:148-190
# No training module import, no PyTorch, and no untrusted code is executed.
DOMAINS = ("math", "code", "prose")
STREAM = "stream"


def scratchpad(steps, answer):
    return f"<think>{steps}</think>\n{answer}"


def load_corpora(args):
    fields = {f"{split}_{d}": getattr(args, f"{split}_{d}", None) for split in ("train", "eval") for d in DOMAINS}
    directory = getattr(args, "corpus_dir", None)
    train_file = getattr(args, "train_file", None)
    eval_file = getattr(args, "eval_file", None)
    focus = getattr(args, "focus_domain", "all")
    if args.smoke:
        if any(fields.values()) or directory or train_file or eval_file or focus != "all":
            raise ValueError("the frozen smoke supplies all six input spans")
        code = git("show", f"{PHASE1}:nexus_expanse/substrate.py")
        prose = git("show", f"{PHASE1}:README.md")
        math_data = lambda lo, hi: b"".join(f"{i}+2={i + 2}\n".encode() for i in range(lo, hi))
        train = dict(math=math_data(0, 50), code=code[:384], prose=prose[:384])
        evaluation = dict(math=math_data(70, 90), code=code[-128:], prose=prose[-128:])
    elif train_file or eval_file:
        if not train_file or not eval_file or directory or any(fields.values()) or focus != "all":
            raise ValueError("--train-file and --eval-file must be supplied together and used alone")
        if not train_file.is_file() or not eval_file.is_file():
            raise ValueError("single-stream inputs must be raw byte files")
        if train_file.samefile(eval_file):
            raise ValueError("single-stream train and eval must be distinct files")
        train, evaluation = ({STREAM: path.read_bytes()} for path in (train_file, eval_file))
    else:
        if directory:
            if any(fields.values()):
                raise ValueError("--corpus-dir cannot be combined with explicit domain files")
            fields = corpus_paths(directory)
        if not all(fields.values()):
            raise ValueError("provide separate --train-* and --eval-* files for math, code, and prose")
        train, evaluation = ({d: fields[f"{split}_{d}"].read_bytes() for d in DOMAINS}
                             for split in ("train", "eval"))
    manifest = {}
    for split, data in (("train", train), ("eval", evaluation)):
        if any(len(raw) < 2 for raw in data.values()):
            raise ValueError("every corpus needs at least two raw bytes")
        manifest[split] = {d: dict(bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest()) for d, raw in data.items()}
    train_hashes = {r["sha256"] for r in manifest["train"].values()}
    eval_hashes = {r["sha256"] for r in manifest["eval"].values()}
    if train_hashes & eval_hashes:
        raise ValueError("train and evaluation corpora contain identical full files")
    return train, evaluation, manifest


# Only the single-stream branch above is invoked; unresolved names in the other
# native branches intentionally remain unresolved rather than fabricating them.

def instruction(p, a):
    return dict(domain='instruction', prompt=p, completion=a)


def code(a, **kwargs):
    return dict(domain='code', prompt='Implement the requested Python routine.\n', completion=a, **kwargs)


def reasoning(i=0, domain='math'):
    return dict(domain=domain, prompt=f'Find the result for {i}+9=', reasoning=f'Add nine to the quantity {i} to obtain {i+9}.', completion=f'{i+9}\n')


def random_unicode(i, n=90):
    rng = random.Random(i)
    return ''.join(rng.choice('東京大阪上海北京台北杭州深圳成都重慶広州京都🚀🌏🧪🧭éáöüabcd0123456789') for _ in range(n))


class Tests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.eval = self.root/'held.bin'
        self.eval.write_bytes(b'heldout-only: red quartz lighthouse with violet lanterns and a copper compass')

    def source(self, rows, name='source.jsonl'):
        p = self.root/name
        p.write_bytes(b''.join((json.dumps(r, ensure_ascii=False)+'\n').encode() for r in rows))
        return b.JSONLAdapter(p)

    def build(self, rows, name='pack', **kw):
        return b.build([self.source(rows)], kw.pop('eval_paths', [self.eval]), self.root/name,
                       min_bytes=kw.pop('min_bytes', 1), max_bytes=kw.pop('max_bytes', 100_000),
                       shard_bytes=kw.pop('shard_bytes', 1024), **kw)

    def stream(self, manifest, name='pack'):
        return b''.join((self.root/name/m['name']).read_bytes() for m in manifest['shards'])

    def rejects(self, row, reason):
        with self.assertRaisesRegex(b.Reject, '^'+reason+'$'):
            b.normalize(row)

    def test_firewall_exact(self):
        raw = self.eval.read_bytes()
        self.assertTrue(b.Firewall([self.eval]).overlaps(raw))
        m = self.build([instruction('Repeat: ',raw.decode()), instruction('Question: ', 'A distinct useful answer.')])
        self.assertEqual(m['rejection_reasons']['eval_overlap'],1)
        self.assertEqual(m['eval_files'][0]['sha256'],b.sha(raw))
        self.assertEqual(m['eval_32byte_overlaps'],0)

    def test_firewall_substring_32_not_31(self):
        raw = self.eval.read_bytes()
        w = raw[5:37]
        fw = b.Firewall([self.eval])
        self.assertTrue(fw.overlaps(b'prefix'+w+b'suffix'))
        self.assertFalse(fw.overlaps(w[:31]))
        self.assertFalse(fw.overlaps(w[:31]+b'!'))

    def test_firewall_utf8_emoji_cjk_unaligned(self):
        raw = ('保護資料🧪🚀漢字かな混合テキストé'+random_unicode(42,30)).encode()
        self.eval.write_bytes(raw)
        fw = b.Firewall([self.eval])
        self.assertTrue(fw.overlaps(raw[1:33]))
        self.assertTrue(fw.overlaps(raw[7:39]))
        m = self.build([instruction('Explain: ',raw.decode()), instruction('Safe: ', 'Different original content.')])
        self.assertEqual(m['rejection_reasons']['eval_overlap'],1)

    def test_firewall_escaped_json_and_hex(self):
        protected = '東京にある歴史的な建築物について詳しく説明する🚀'
        p = self.root/'held.jsonl'
        p.write_text(json.dumps({'turns':[protected], 'prompt_hex':(b'0123456789abcdef'*2).hex()})+'\n',encoding='utf-8')
        fw = b.Firewall([p])
        self.assertTrue(fw.overlaps(protected.encode()))
        self.assertTrue(fw.overlaps(b'0123456789abcdef'*2))

    def test_firewall_cross_record_and_shard(self):
        a = instruction('One: ', 'The first distinct explanation ends here.')
        c = instruction('Second original prompt: ', 'A different explanation follows.')
        ra, rc = b.normalize(a).raw,b.normalize(c).raw
        self.eval.write_bytes(ra[-17:]+rc[:15])
        self.assertFalse(b.Firewall([self.eval]).overlaps(ra))
        self.assertFalse(b.Firewall([self.eval]).overlaps(rc))
        m = self.build([a,c],shard_bytes=max(len(ra),len(rc)))
        self.assertEqual(m['rejection_reasons']['eval_overlap'],1)
        self.assertEqual(self.stream(m),ra)

    def test_eval_chunk_boundary(self):
        prefix=b'x'*(1024*1024-11)
        payload=b'0123456789abcdefghijklmnopqrstuvwxyz'
        self.eval.write_bytes(prefix+payload)
        fw=b.Firewall([self.eval])
        self.assertTrue(fw.overlaps(payload[:32]))

    def test_all_eight_eval_files_and_missing(self):
        paths = []
        for i in range(8):
            p=self.root/f'held-{i}.bin'; p.write_bytes(random_unicode(i+900,30).encode()); paths.append(p)
        m=self.build([instruction('Unique: ', 'Independent useful response.')],eval_paths=paths,expected_eval_files=8)
        self.assertEqual(len(m['eval_files']),8)
        with self.assertRaises(ValueError):
            b.Firewall(paths[:-1],8)
        with self.assertRaises(ValueError):
            b.Firewall([paths[0],paths[0]])
        with self.assertRaises(FileNotFoundError):
            b.Firewall([self.root/'missing.bin'])

    def test_corrupt_eval_fails_closed(self):
        p=self.root/'bad.jsonl'; p.write_bytes(b'{broken document with more than thirty-two bytes!')
        with self.assertRaises(ValueError):
            self.build([instruction('q','useful answer')],eval_paths=[p])
        self.assertFalse((self.root/'pack').exists())

    def test_math_budget_raw_utf8(self):
        rows=[reasoning(i) for i in range(40)]
        nonmath=[instruction(f'Question {i}: ',random_unicode(i,90)) for i in range(6)]
        m=self.build(rows+nonmath)
        n=sum(len(b.normalize(r).raw) for r in nonmath)
        self.assertEqual(m['domain_raw_bytes']['instruction'],n)
        self.assertGreater(m['domain_raw_bytes']['math'],0)
        self.assertLessEqual(100*m['domain_raw_bytes']['math'],15*m['total_raw_bytes'])
        self.assertGreater(m['rejection_reasons']['math_formal_budget'],0)
        self.assertEqual(sum(m['domain_raw_bytes'].values()),len(self.stream(m)))

    def test_formal_logic_combined_cap(self):
        rows=[instruction(f'Question {i}: ',random_unicode(i,80)) for i in range(8)]
        rows += [reasoning(0),reasoning(100,'logic_reasoning')]+[reasoning(i+200,'logic_reasoning') for i in range(20)]
        m=self.build(rows)
        d=m['domain_raw_bytes']
        self.assertGreater(d['math'],0); self.assertGreater(d['logic_reasoning'],0)
        self.assertLessEqual(100*(d['math']+d['logic_reasoning']),15*m['total_raw_bytes'])

    def test_exact_15_percent_boundary(self):
        # Find a framed capped record of length divisible by 3, then engineer
        # exactly 85:15 byte proportions; character lengths are not the metric.
        row=reasoning(41)
        while len(b.normalize(row).raw)%3: row['prompt']+=' '
        size=len(b.normalize(row).raw)
        target=size*17//3
        p='Q: '
        # Construct enough varying UTF8 bytes, trim without breaking codepoints.
        answer=''.join(random.Random(15+i).choice('東京abcdefghi0123456789') for i in range(target))
        while len((p+answer).encode())+2>target: answer=answer[:-1]
        answer+='x'*(target-len((p+answer).encode())-2)
        m=self.build([instruction(p,answer),row,reasoning(999)])
        self.assertEqual(m['math_share'],0.15)
        self.assertEqual(m['rejection_reasons']['math_formal_budget'],1)

    def test_math_only_fails_closed(self):
        with self.assertRaisesRegex(ValueError,'below required minimum'):
            self.build([reasoning(5)])
        self.assertFalse((self.root/'pack').exists())

    def test_python_ast_and_continuation(self):
        r=code('def add(a,b):\n    return a+b\n')
        self.assertIn(b'return a+b', b.normalize(r).raw)
        r=dict(domain='code',prompt='# Add values.\ndef add(a,b):\n    ',completion='return a+b\n',code_mode='continuation')
        self.assertEqual(b.normalize(r).raw,(r['prompt']+r['completion']).encode()+b'\n\n')

    def test_python_syntax_and_context(self):
        self.rejects(code('def bad(:\n    return 2'),'python_syntax')
        self.rejects(code('return 4'),'python_syntax')

    def test_python_stubs(self):
        for text in ('def f():\n    pass\n','def f():\n    """doc"""\n    pass\n','def f():\n    ...\n','def f():\n    raise NotImplementedError()\n'):
            with self.subTest(text=text): self.rejects(code(text),'python_stub')

    def test_all_language_code_placeholder_and_stub_rejection(self):
        # Mixed/non-Python placeholder markers (case-insensitive) and pass/... bodies must be rejected.
        cases = [
            ('mixed_code', '```rust\nfn solve() {\n    // Your implementation here\n}\n```\n'),
            ('mixed_code', '```python\ndef solve(x):\n    # YOUR CODE HERE\n    return x\n```\n'),
            ('javascript', 'function solve(x) {\n  // Write your code below\n  return x;\n}\n'),
            ('csharp', 'public int Solve() { /* Implement this */ return 0; }\n'),
            ('go', 'func Solve() int {\n    // TODO: fill in\n    return 0\n}\n'),
            ('python', 'def solve(x):\n    # todo finish later\n    return x\n'),
            ('cpp', 'int solve() {\n    // todo add logic\n    return 0;\n}\n'),
            ('c', 'int solve(void) {\n    /* TODO implement */\n    return 0;\n}\n'),
            ('mixed_code', '```python\ndef solve():\n    raise NotImplementedError("stub")\n```\n'),
            ('mixed_code', 'Here is the outline:\n```python\ndef solve(x):\n    pass\n```\n'),
            ('mixed_code', '```python\ndef solve(x):\n    """Docstring."""\n    ...\n```\n'),
            ('mixed_code', 'def solve(x): pass\n'),
            ('mixed_code', 'def solve(x): ...\n'),
        ]
        for lang, text in cases:
            with self.subTest(lang=lang, text=text):
                self.rejects(code(text, language=lang), 'code_stub')
        # Valid non-Python and mixed_code implementations must still be accepted.
        good_rust = code('```rust\nfn add(a: i32, b: i32) -> i32 {\n    a + b\n}\n```\n', language='mixed_code')
        self.assertIn(b'a + b', b.normalize(good_rust).raw)
        good_py_fenced = code('```python\ndef add(a, b):\n    return a + b\n```\n', language='mixed_code')
        self.assertIn(b'return a + b', b.normalize(good_py_fenced).raw)

    def test_static_mode_never_executes(self):
        marker=self.root/'unexpected.txt'
        row=code(f'open({str(marker)!r}, "w").write("bad")\nassert True\n')
        m=self.build([row])
        self.assertFalse(marker.exists())
        self.assertEqual(m['verification']['not_executed'],1)
        self.assertEqual(m['candidate_python_execution_by_builder'],0)

    def test_restricted_verifier_pass_and_fail(self):
        src='def f(x):\n    return x*3\n'
        self.assertTrue(b.restricted_verify(src,[{'args':[4],'expected':12}]))
        self.assertFalse(b.restricted_verify(src,[{'args':[4],'expected':13}]))
        self.assertTrue(b.restricted_verify(src+'assert f(3) == 9\n',None))
        self.assertFalse(b.restricted_verify(src+'assert f(3) == 8\n',None))

    def test_restricted_verifier_blocks_side_effects(self):
        marker=self.root/'forbidden.txt'
        src=f'def f(x):\n    return open({str(marker)!r}, "w").write("bad")\n'
        self.assertFalse(b.restricted_verify(src,[{'args':[1],'expected':3}]))
        self.assertFalse(marker.exists())
        self.assertFalse(b.restricted_verify('def f(x):\n    return x if x else __import__("os")\n',[{'args':[1],'expected':1}]))
        self.assertFalse(b.restricted_verify('def f(x):\n    return 9**999999999\n',[{'args':[1],'expected':0}]))

    def test_restricted_timeout_fails_closed(self):
        with patch.object(b.subprocess,'run',side_effect=subprocess.TimeoutExpired('worker',2)):
            self.assertFalse(b.restricted_verify('def f(x):\n    return x\n',[{'args':[1],'expected':1}]))

    def test_verifier_hook_rejection_and_audit(self):
        rows=[code('def f(x):\n    return x+1\n',tests=[{'args':[1],'expected':2}]),
              code('def g(x):\n    return x+2\n',tests=[{'args':[1],'expected':99}])]
        m=self.build(rows,verifier=b.restricted_verify)
        self.assertEqual(m['verification'],{'passed':1,'failed':1})
        self.assertEqual(m['rejection_reasons']['verification_failed'],1)
        self.assertEqual(m['verification_mode'],'restricted_interpreter')

    def test_verifier_hook_not_called_on_eval_overlap(self):
        text='def f(x):\n    return x + 19373829\n'
        self.eval.write_bytes(text.encode())
        seen=[]
        def hook(*args): seen.append(args); return True
        m=self.build([code(text,tests=[]),instruction('q','Other useful answer.')],verifier=hook)
        self.assertFalse(seen); self.assertEqual(m['rejection_reasons']['eval_overlap'],1)

    def test_reasoning_format(self):
        self.rejects(dict(domain='math',prompt='3+2=',completion='5'),'reasoning_format')
        self.rejects(dict(domain='math',prompt='3+2=',reasoning='Add three and two.',completion='5\n6'),'final_answer_format')
        r=reasoning(2)
        framed=scratchpad(r.pop('reasoning'),r['completion'])
        r['completion']=framed
        self.assertEqual(b.normalize(r).raw,(r['prompt']+framed).encode()+b'\n\n')

    def test_empty_loop_truncation(self):
        self.rejects(instruction('p','  '),'empty_output')
        self.rejects(instruction('p','todo'),'low_signal_output')
        self.rejects(instruction('p','東京🚀'*40),'low_signal_output')
        self.rejects(instruction('p','a'*90),'low_signal_output')
        self.rejects(instruction('p','A useful start...'),'truncated')
        self.rejects(dict(instruction('p','A useful start.'),finish_reason='length'),'truncated')
        self.rejects(instruction('p','```python\ndef f():\n    return 3'),'truncated')

    def test_exact_and_near_duplicate(self):
        common=random_unicode(6,110)
        rows=[instruction('Prompt A: ',common),instruction('Prompt A: ',common),
              instruction('Different prompt: ','prefix '+common+' a unique suffix')]
        m=self.build(rows)
        self.assertEqual(m['rejection_reasons'],{'exact_duplicate':1,'near_duplicate_64byte':1})
        self.assertEqual(m['accepted_records']['instruction'],1)

    def test_winnowing_shifted_long_overlap(self):
        common=random_unicode(91,55).encode()
        self.assertGreaterEqual(len(common),127)
        self.assertTrue(b.anchors(b'A'+common+b'B')&b.anchors(b'0123456789'+common+b'XYZ'))
        self.assertEqual(b.anchors(b'x'*63),set())

    def test_deterministic_fixture_shards_and_manifest(self):
        a=b.FixtureAdapter(40,164)
        def build_at(name):
            return b.build([a],[self.eval],self.root/name,min_bytes=1,max_bytes=8000,shard_bytes=220)
        m=build_at('pack'); n=build_at('again')
        self.assertEqual(m,n); self.assertTrue(m['synthetic_fixture'])
        self.assertGreater(len(m['shards']),1)
        for f in (self.root/'pack').iterdir(): self.assertEqual(f.read_bytes(),(self.root/'again'/f.name).read_bytes())
        for meta in m['shards']:
            raw=(self.root/'pack'/meta['name']).read_bytes()
            self.assertEqual(meta['sha256'],b.sha(raw)); self.assertLessEqual(len(raw),220)
        self.assertEqual(m['stream_sha256'],b.sha(self.stream(m)))
        self.assertEqual(m['input_records'],sum(m['accepted_records'].values())+sum(m['rejection_reasons'].values()))

    def test_corrupt_inputs_continue(self):
        p=self.root/'source.jsonl'
        good=json.dumps(instruction('Hello: ','A sensible and independent answer.')).encode()+b'\n'
        p.write_bytes(b'bad json\n\xff\n[]\n{"domain":"instruction","prompt":"x","completion":"\\ud800"}\n{"domain":"instruction","prompt":"x","completion":2}\n'+good)
        m=b.build([b.JSONLAdapter(p)],[self.eval],self.root/'pack',min_bytes=1)
        self.assertEqual(m['input_records'],6)
        self.assertEqual(m['rejection_reasons'],{'invalid_schema':1,'invalid_utf8':1,'malformed_input':3})

    def test_oversize_line_recovers_next_row(self):
        p=self.root/'big.jsonl'; p.write_bytes(b'x'*200+b'\n'+json.dumps(instruction('q','Good answer.')).encode()+b'\n')
        with patch.object(b,'MAX_LINE',100):
            data=list(b.JSONLAdapter(p).records())
        self.assertEqual(len(data),2); self.assertEqual(data[0].error,'oversize_input'); self.assertIsNone(data[1].error)

    def test_plain_text_and_aliases(self):
        p=self.root/'plain.txt'; p.write_bytes('問: \n---ANSWER---\n答えはここです。'.encode())
        m=b.build([b.TextAdapter(p,'instruction')],[self.eval],self.root/'pack',min_bytes=1)
        self.assertEqual(self.stream(m),'問: 答えはここです。\n\n'.encode())
        self.assertEqual(b.normalize({'domain':'instruction','instruction':'q\n','response':'a'}).raw,b'q\na\n\n')

    def test_target_capacity_and_minimum(self):
        a=instruction('Q: ','An independent short answer.')
        z=instruction('Other: ',random_unicode(1,100))
        m=self.build([a,z],max_bytes=100,shard_bytes=1024)
        self.assertEqual(m['rejection_reasons']['target_capacity'],1)
        self.assertLessEqual(m['total_raw_bytes'],100)
        with self.assertRaises(ValueError): self.build([a],name='small',min_bytes=100)
        self.assertFalse((self.root/'small').exists())

    def test_never_overwrite_existing_pack(self):
        a=instruction('Q: ','An independent short answer.')
        m=self.build([a]); old=(self.root/'pack'/'manifest.json').read_bytes()
        with self.assertRaises(FileExistsError): self.build([a])
        self.assertEqual((self.root/'pack'/'manifest.json').read_bytes(),old)

    def test_eval_mutation_prevents_publish(self):
        class Mutating:
            def provenance(self): return {'kind':'test'}
            def records(inner):
                self.eval.write_bytes(b'new content, sufficiently long to change the holdout')
                yield b.Input(instruction('q','An original response.'))
        with self.assertRaisesRegex(ValueError,'changed'):
            b.build([Mutating()],[self.eval],self.root/'pack',min_bytes=1)
        self.assertFalse((self.root/'pack').exists())

    def test_native_format_and_actual_loader_source_excerpt(self):
        row=reasoning(21)
        expected=(row['prompt']+scratchpad(row['reasoning'],row['completion'])).encode()+b'\n\n'
        self.assertEqual(b.normalize(row).raw,expected)
        rows=[instruction('Instruction: ',random_unicode(80,250)),row,
              dict(domain='code',prompt='# Increment a value.\ndef f(x):\n    ',completion='return x+1\n',code_mode='continuation')]
        m=self.build(rows,shard_bytes=1024)
        raw=self.stream(m); stream=self.root/'stream-train.bin'; stream.write_bytes(raw)
        train,evaluation,receipt=load_corpora(SimpleNamespace(smoke=False,train_file=stream,eval_file=self.eval))
        self.assertEqual(train['stream'],raw); self.assertEqual(evaluation['stream'],self.eval.read_bytes())
        self.assertEqual(receipt['train']['stream']['sha256'],m['stream_sha256'])
        self.assertIn(expected,raw)
        # Optional stronger source comparison on a real local pinned checkout.
        root=os.environ.get('NEXUS_PHASE71_ROOT')
        if root:
            for path, blob, fn in [('benchmarks/gate17_gpu_scaling_harness.py','7c458dfc6c02327d32cd901470fdaf5cdfe1f852',load_corpora),
                                   ('scripts/prepare_reasoning_curriculum.py','299e9ddf365bc0bc13be5c0ec4b6ace5f471eed8',scratchpad)]:
                contents=(Path(root)/path).read_bytes()
                git_blob=hashlib.sha1(f'blob {len(contents)}\0'.encode()+contents).hexdigest()
                self.assertEqual(git_blob,blob)
                actual=next(n for n in ast.parse(contents).body if isinstance(n,ast.FunctionDef) and n.name==fn.__name__)
                self.assertEqual(ast.dump(actual),ast.dump(ast.parse(inspect.getsource(fn)).body[0]))

    def test_step_estimate_is_floor_and_explicit(self):
        m=self.build([instruction('q: ',random_unicode(7,120))],context=8,batch=2,grad_accum=3)
        e=m['recommended_1_5_epoch_steps']
        self.assertEqual(e['optimizer_steps_floor'],3*(m['total_raw_bytes']-1)//(2*48))
        self.assertFalse(e['live_geometry_verified'])

    def test_cli_fixture(self):
        cmd=[sys.executable,str(Path(b.__file__).resolve()),'--fixture-count','20','--eval',str(self.eval),'--expected-eval-files','1','--out',str(self.root/'cli'),'--min-bytes','1','--max-bytes','5000']
        r=subprocess.run(cmd,capture_output=True,check=True,timeout=10)
        m=json.loads(r.stdout); self.assertTrue(m['synthetic_fixture']); self.assertEqual(m['eval_32byte_overlaps'],0)


if __name__ == '__main__':
    unittest.main()
