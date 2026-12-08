"""Phase 92B: exact, bounded offline byte export; no teacher dependency in reader."""
from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import struct
from typing import Protocol

import torch

DOMAINS = ('prose', 'code', 'instruction', 'math', 'calibration')
FORMAT = 'phase92b-sharded-v1'
POLICY = 'nonempty-byte-token-conditioned-at-each-token-draw-v1'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def json_bytes(obj):
    return (json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode()


def atomic(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    if os.name == 'posix':
        fd = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


class TeacherLogitsProvider(Protocol):
    vocabulary: dict[int, bytes]
    provenance: dict
    forward_calls: int

    def logits(self, history: tuple[int, ...]) -> torch.Tensor: ...


class MockBPETeacher:
    """All 256 singleton bytes plus overlapping, duplicate and UTF-8 tokens."""
    def __init__(self):
        self.vocabulary = dict(enumerate([bytes([i]) for i in range(256)] +
            [b'ab', b'ab', b'abc', b'def', '中'.encode(), '🙂'.encode()]))
        self.forward_calls = 0
        self.provenance = {'teacher': 'mock-v1', 'policy': POLICY}

    def logits(self, history):
        self.forward_calls += 1
        seed = sum((i + 1) * (v + 1) for i, v in enumerate(history)) % 97
        ids = torch.arange(len(self.vocabulary), dtype=torch.float64)
        return ((ids * 17 + seed) % 97) / 20 - 3


def bytelevel_inverse():
    # GPT-2 reversible bytes-to-Unicode mapping; NOT decode([token_id]).
    base = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = base.copy()
    extra = 0
    for b in range(256):
        if b not in base:
            base.append(b)
            chars.append(256 + extra)
            extra += 1
    return dict(zip(map(chr, chars), base))


def bytelevel_vocab(tokenizer_json, special_ids):
    if tokenizer_json.get('model', {}).get('type') != 'BPE' or tokenizer_json.get('decoder', {}).get('type') != 'ByteLevel':
        raise ValueError('unsupported tokenizer: require BPE with ByteLevel decoder')
    inverse = bytelevel_inverse()
    vocab = {}
    for token, idx in tokenizer_json['model']['vocab'].items():
        if idx in special_ids:
            continue
        try:
            raw = bytes(inverse[c] for c in token)
        except KeyError as exc:
            raise ValueError('unmapped byte-level vocabulary symbol') from exc
        if not raw or idx in vocab:
            raise ValueError('empty or duplicate token ID')
        vocab[idx] = raw
    for entry in tokenizer_json.get('added_tokens', []):
        idx = entry['id']
        if idx in special_ids:
            continue
        # ASCII/ByteLevel symbols have a context-independent byte decoding.
        # Refuse other added-token decoder behavior instead of guessing.
        try:
            raw = bytes(inverse[c] for c in entry['content'])
        except KeyError as exc:
            raise ValueError('unsupported non-special added token') from exc
        if not raw or (idx in vocab and vocab[idx] != raw):
            raise ValueError('ambiguous added token')
        vocab[idx] = raw
    return vocab


class HuggingFaceCausalTeacher:
    """Local safetensors only; explicit BOS, T=1, no remote/custom code.

    Excludes non-byte/special IDs from each token draw (declared policy, not
    unconditioned EOS-aware model likelihood). Supports verified ByteLevel BPE.
    """
    def __init__(self, path, *, max_context=256, vram_gib=7.5, bos_id=None):
        if not 0 < vram_gib < 8 or max_context < 2:
            raise ValueError('require VRAM budget <8 GiB and context >=2')
        path = Path(path).resolve(strict=True)
        if not path.is_dir():
            raise ValueError('teacher must be a local directory')
        os.environ['HF_HUB_OFFLINE'] = '1'
        os.environ['TRANSFORMERS_OFFLINE'] = '1'
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for real teacher')
        self.limit = int(vram_gib * 2**30)
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(1., self.limit / total), 0)
        torch.cuda.reset_peak_memory_stats(0)
        tok = AutoTokenizer.from_pretrained(str(path), local_files_only=True, trust_remote_code=False, use_fast=True)
        if not tok.is_fast:
            raise ValueError('fast tokenizer required')
        self.bos = tok.bos_token_id if bos_id is None else bos_id
        if self.bos is None or self.bos not in tok.all_special_ids:
            raise ValueError('explicit special BOS required; supply --bos-id if tokenizer has none')
        spec = json.loads(tok.backend_tokenizer.to_str())
        self.vocabulary = bytelevel_vocab(spec, set(tok.all_special_ids) | {self.bos})
        # Hash every local model asset before loading. No .bin pickle checkpoints.
        assets = {p.relative_to(path).as_posix(): file_sha(p) for p in sorted(path.rglob('*')) if p.is_file()}
        self.provenance = {'teacher_assets': assets, 'bos': self.bos, 'policy': POLICY,
                           'torch': str(torch.__version__), 'transformers': transformers.__version__, 'max_context': max_context,
                           'vram_limit_bytes': self.limit, 'dtype': 'float16'}
        self.model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True,
                    trust_remote_code=False, use_safetensors=True, torch_dtype=torch.float16).eval().to('cuda:0')
        self.max_context = min(max_context, getattr(self.model.config, 'max_position_embeddings', max_context))
        if self.bos < 0 or self.bos >= self.model.config.vocab_size or max(self.vocabulary, default=-1) >= self.model.config.vocab_size:
            raise ValueError('token IDs outside model vocabulary')
        self.forward_calls = 0
        self.check_memory()

    def check_memory(self):
        if torch.cuda.max_memory_reserved(0) >= self.limit:
            raise RuntimeError('teacher CUDA allocator peak exceeded budget')

    @torch.inference_mode()
    def logits(self, history):
        if len(history) + 1 > self.max_context:
            raise ValueError('teacher context cap exceeded; no sliding truncation')
        x = torch.tensor([[self.bos, *history]], dtype=torch.long, device='cuda:0')
        self.forward_calls += 1
        y = self.model(input_ids=x, use_cache=False).logits[0, -1].to(device='cpu', dtype=torch.float64)
        self.check_memory()
        return y


class _TrieNode:
    def __init__(self):
        self.children = {}
        self.terminals = []


class BPEByteTrie:
    """Exact forward filtering over token histories; bounded, never pruned."""
    def __init__(self, vocabulary):
        if not vocabulary or any(type(i) is not int or i < 0 or not isinstance(b, bytes) or not b for i, b in vocabulary.items()):
            raise ValueError('nonempty byte vocabulary required')
        self.vocab = dict(vocabulary)
        self.ids = sorted(vocabulary)
        self.index = torch.tensor(self.ids, dtype=torch.long)
        self.first = torch.tensor([vocabulary[i][0] for i in self.ids], dtype=torch.long)
        self.groups = [[] for _ in range(256)]
        self.root = _TrieNode()
        for j, i in enumerate(self.ids):
            self.groups[vocabulary[i][0]].append((j, i))
            node = self.root
            for byte in vocabulary[i]:
                if byte not in node.children:
                    node.children[byte] = _TrieNode()
                node = node.children[byte]
            node.terminals.append(j)

    def probabilities(self, logits):
        z = torch.as_tensor(logits, dtype=torch.float64, device='cpu').detach()
        if z.ndim != 1 or z.numel() <= self.ids[-1]:
            raise ValueError('invalid teacher logits shape')
        z = z[self.index]
        if torch.isnan(z).any() or torch.isposinf(z).any() or not torch.isfinite(z).any():
            raise ValueError('invalid teacher logits')
        p = z.softmax(0)
        if ((p == 0) & torch.isfinite(z)).any():
            raise ValueError('teacher probability underflow')
        return p

    def token_likelihood(self, logits, token_id):
        """Prefix chain times STOP times alias probability = token probability."""
        p = self.probabilities(logits).tolist()
        token = self.vocab[token_id]
        def mass(node):
            return math.fsum([*(p[j] for j in node.terminals),
                              *(mass(child) for child in node.children.values())])
        node = self.root
        parent_mass = math.fsum(p)
        product = 1.
        for byte in token:
            node = node.children[byte]
            child_mass = mass(node)
            if child_mass <= 0:
                raise ValueError('zero token likelihood')
            product *= child_mass / parent_mass
            parent_mass = child_mass
        terminal = math.fsum(p[j] for j in node.terminals)
        selected = p[self.ids.index(token_id)]
        if terminal <= 0 or selected <= 0:
            raise ValueError('zero token likelihood')
        return product * (terminal / parent_mass) * (selected / terminal)

    def rows(self, observed, teacher, *, max_states=4096, max_calls=100000):
        if max_states < 1 or max_calls < 1:
            raise ValueError('positive state and call budgets required')
        states = {((), b''): 1.}
        calls = 0
        for actual in observed:
            row = torch.zeros(256, dtype=torch.float64)
            nxt = defaultdict(float)
            def add(h, pending, w):
                if w <= 0:
                    return
                key = (h, pending)
                if key not in nxt and len(nxt) >= max_states:
                    raise RuntimeError('exact state cap exceeded; no pruning')
                nxt[key] += w
            for (history, pending), weight in states.items():
                if pending:
                    row[pending[0]] += weight
                    if pending[0] == actual:
                        add(history, pending[1:], weight)
                else:
                    if calls >= max_calls:
                        raise RuntimeError('teacher call budget exceeded')
                    calls += 1
                    p = self.probabilities(teacher.logits(history))
                    row.scatter_add_(0, self.first, p * weight)
                    for j, i in self.groups[actual]:
                        v = float(p[j])
                        if v > 0:
                            w = weight * v
                            if w == 0:
                                raise ValueError('history probability underflow')
                            add(history + (i,), self.vocab[i][1:], w)
            evidence = float(row[actual])
            if not math.isclose(float(row.sum()), 1., abs_tol=1e-10, rel_tol=0) or evidence <= 0:
                raise ValueError('invalid mass or impossible byte')
            if not math.isclose(math.fsum(nxt.values()), evidence, abs_tol=1e-12, rel_tol=1e-10):
                raise ValueError('posterior mass mismatch')
            yield row / row.sum()
            states = {s: w / evidence for s, w in nxt.items()}
            if any(w <= 0 or not math.isfinite(w) for w in states.values()):
                raise ValueError('posterior underflow or overflow')


def windows(data):
    return (data[i:i+32] for i in range(max(0, len(data)-31)))


def corpus_plan(train_manifest, eval_manifest, max_bytes, max_document_bytes):
    """Explicit ordered file lists; every document independently resets context."""
    if max_bytes < 1 or max_document_bytes < 1:
        raise ValueError('positive byte limits required')
    def load(path):
        p = Path(path)
        entries = json.loads(p.read_bytes())
        if not isinstance(entries, list) or not entries:
            raise ValueError('nonempty JSON manifest list required')
        return [(p.parent / e['path'], e.get('domain')) for e in entries]
    held = set()
    held_hashes = []
    suffix = b''
    for path, _ in load(eval_manifest):
        h = hashlib.sha256()
        count = 0
        with path.open('rb') as f:
            for block in iter(lambda: f.read(1 << 20), b''):
                h.update(block)
                count += len(block)
                held.update(windows(suffix + block))
                suffix = (suffix + block)[-31:]
        if not count:
            raise ValueError('empty held-out file')
        held_hashes.append(h.hexdigest())
    docs, paths, counts = [], [], dict.fromkeys(DOMAINS, 0)
    total = 0
    suffix = b''
    for path, domain in load(train_manifest):
        if domain not in DOMAINS:
            raise ValueError('unknown corpus domain')
        if total >= max_bytes:
            break
        with path.open('rb') as f:
            data = f.read(min(max_bytes-total, max_document_bytes)+1)
        if len(data) > max_document_bytes and max_bytes-total > max_document_bytes:
            raise ValueError('document too large; prepare independent bounded files')
        if len(data) > max_bytes-total:
            # Never truncate through a UTF-8 codepoint.
            data = data[:max_bytes-total]
            try:
                data.decode('utf-8')
            except UnicodeDecodeError as e:
                if e.reason != 'unexpected end of data' or e.end != len(data):
                    raise
                data = data[:e.start]
        if not data:
            break
        data.decode('utf-8', errors='strict')
        if any(w in held for w in windows(suffix + data)):
            raise ValueError('held-out 32-byte overlap')
        docs.append({'offset': total, 'length': len(data), 'sha256': sha(data), 'domain': domain})
        paths.append(path)
        counts[domain] += len(data)
        total += len(data)
        suffix = (suffix + data)[-31:]
    if not total or not all(counts.values()) or counts['math'] * 100 > total * 15:
        raise ValueError('require all five domains and math byte share <=15%')
    return docs, paths, {'count': total, 'domain_bytes': counts, 'math_bytes': counts['math'],
                        'math_share': counts['math']/total, 'overlap_window': 32, 'overlap_count': 0,
                        'heldout_sha256': held_hashes}


def record(k):
    if k != 8:
        raise ValueError('Phase 92B requires top-k=8')
    return struct.Struct('<8B8ef')


def pack_row(row, k=8):
    p = torch.as_tensor(row, dtype=torch.float64, device='cpu')
    if p.shape != (256,) or not torch.isfinite(p).all() or (p < 0).any() or not math.isclose(float(p.sum()), 1., abs_tol=1e-10, rel_tol=0):
        raise ValueError('invalid byte row')
    order = torch.argsort(p, descending=True, stable=True)
    return record(k).pack(*order[:k].tolist(), *p[order[:k]].tolist(), float(p[order[k:]].sum()))


def groups(docs, shard_bytes):
    if shard_bytes < 1:
        raise ValueError('positive shard size required')
    first, size = 0, 0
    for i, d in enumerate(docs):
        if d['length'] > shard_bytes:
            raise ValueError('document exceeds shard row cap')
        if size and size + d['length'] > shard_bytes:
            yield first, i, size
            first, size = i, 0
        size += d['length']
    if size:
        yield first, len(docs), size


def validate_shards(out, m, *, complete=False):
    expected = list(groups(m['documents'], m['shard_rows']))
    if len(m['shards']) > len(expected) or complete and len(m['shards']) != len(expected):
        raise ValueError('invalid shard count')
    for i, s in enumerate(m['shards']):
        a, b, n = expected[i]
        name = f'shard_{i:04d}.bin'
        p = out / name
        if (s['name'], s['first_document'], s['end_document'], s['count']) != (name, a, b, n) or s['bytes'] != n*record(m['k']).size or p.stat().st_size != s['bytes'] or file_sha(p) != s['sha256']:
            raise ValueError('shard custody mismatch')


def build_cache(out, plan, teacher, *, top_k=8, shard_rows=65536, max_states=4096, max_calls=100000, resume=False):
    docs, paths, audit = plan
    rec = record(top_k)
    if len(docs) != len(paths) or not docs or audit['math_bytes']*100 > audit['count']*15 or audit['overlap_count'] != 0:
        raise ValueError('invalid corpus plan')
    out = Path(out)
    trie = BPEByteTrie(teacher.vocabulary)
    vocab_hash = sha(json_bytes([(i, teacher.vocabulary[i].hex()) for i in sorted(teacher.vocabulary)]))
    frozen = dict(audit, format=FORMAT, k=top_k, temperature=1., record_bytes=rec.size,
                  shard_rows=shard_rows, documents=docs, max_states=max_states, max_calls=max_calls,
                  provenance=dict(teacher.provenance, vocabulary_sha256=vocab_hash,
                                  exporter_sha256=file_sha(__file__)))
    layout = list(groups(docs, shard_rows))
    out.mkdir(parents=True, exist_ok=True)
    # Exclusive lock; stale lock requires operator custody check before removal.
    lock = out / '.writer.lock'
    fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(fd)
    try:
        journal = out / 'progress.json'
        manifest = out / 'manifest.json'
        if journal.exists():
            if not resume:
                raise FileExistsError('use --resume')
            m = json.loads(journal.read_bytes())
            if m['frozen'] != frozen:
                raise ValueError('resume input/provenance mismatch')
        else:
            if any(p != lock for p in out.iterdir()):
                raise FileExistsError('output is not empty')
            m = {'frozen': frozen, 'shards': []}
            atomic(journal, json_bytes(m))
        validate_shards(out, dict(frozen, shards=m['shards']))
        if manifest.exists():
            if len(m['shards']) != len(layout):
                raise ValueError('published incomplete manifest')
            expected = final_manifest(frozen, m['shards'])
            if manifest.read_bytes() != json_bytes(expected):
                raise ValueError('published manifest mismatch')
            # Recover if crash between manifest and sidecar publication.
            digest = sha(manifest.read_bytes())
            side = out / 'manifest.sha256'
            if side.exists() and side.read_text().strip() != digest:
                raise ValueError('published digest mismatch')
            atomic(side, (digest+'\n').encode())
            return expected
        for i, (a, b, n) in enumerate(layout):
            if i < len(m['shards']):
                continue
            name = f'shard_{i:04d}.bin'
            dest = out / name
            tmp = dest.with_suffix('.part')
            if dest.exists():
                # Unjournaled rename may have completed before crash. Never trust it.
                # Rebuild only under explicitly requested resume.
                if not resume:
                    raise FileExistsError(dest)
                dest.unlink()
            calls = teacher.forward_calls
            with tmp.open('wb') as f:
                for d, path in zip(docs[a:b], paths[a:b]):
                    with path.open('rb') as src:
                        data = src.read(d['length'])
                    if len(data) != d['length'] or sha(data) != d['sha256']:
                        raise ValueError('corpus changed after audit')
                    for row in trie.rows(data, teacher, max_states=max_states, max_calls=max_calls):
                        f.write(pack_row(row, top_k))
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, dest)
            m['shards'].append({'name': name, 'first_document': a, 'end_document': b,
                                'count': n, 'bytes': n*rec.size, 'sha256': file_sha(dest),
                                'offline_forward_calls': teacher.forward_calls-calls})
            atomic(journal, json_bytes(m))
        result = final_manifest(frozen, m['shards'])
        atomic(manifest, json_bytes(result))
        atomic(out/'manifest.sha256', (sha(manifest.read_bytes())+'\n').encode())
        return result
    finally:
        lock.unlink()


def final_manifest(frozen, shards):
    return dict(frozen, shards=shards, complete=True,
                offline_forward_calls=sum(s['offline_forward_calls'] for s in shards),
                payload_bytes=sum(s['bytes'] for s in shards), payload_bytes_per_byte=frozen['record_bytes'])


@dataclass(frozen=True)
class CachedByteBatch:
    ids: torch.Tensor
    probabilities: torch.Tensor
    tail_mass: torch.Tensor
    temperature: float = 1.

    def to(self, device):
        return CachedByteBatch(self.ids.to(device), self.probabilities.to(device), self.tail_mass.to(device), self.temperature)


class StudentCacheReader:
    """Disk only. Structurally compatible with Phase 92 CachedByteBatch loss."""
    donor_forward_calls = 0

    def __init__(self, path, *, expected_manifest_sha256):
        self.path = Path(path)
        raw = (self.path/'manifest.json').read_bytes()
        if sha(raw) != expected_manifest_sha256 or sha(raw) != (self.path/'manifest.sha256').read_text().strip():
            raise ValueError('manifest digest mismatch')
        m = self.manifest = json.loads(raw)
        self.rec = record(m['k'])
        if m['format'] != FORMAT or m['complete'] is not True or m['record_bytes'] != self.rec.size or m['temperature'] != 1. or m['overlap_window'] != 32 or m['overlap_count'] != 0 or not m['heldout_sha256']:
            raise ValueError('invalid manifest')
        total, counts = 0, dict.fromkeys(DOMAINS, 0)
        for d in m['documents']:
            if d['offset'] != total or type(d['length']) is not int or d['length'] <= 0 or d['domain'] not in counts:
                raise ValueError('invalid document index')
            total += d['length']
            counts[d['domain']] += d['length']
        if not all(counts.values()) or total != m['count'] or counts != m['domain_bytes'] or counts['math'] != m['math_bytes'] or counts['math']*100 > total*15 or counts['math']/total != m['math_share']:
            raise ValueError('invalid corpus accounting')
        validate_shards(self.path, m, complete=True)
        self.by_doc = {i: s for s in m['shards'] for i in range(s['first_document'], s['end_document'])}

    def read_document(self, index, data, *, start=0, length=None):
        docs = self.manifest['documents']
        if not 0 <= index < len(docs):
            raise IndexError(index)
        d = docs[index]
        if len(data) != d['length'] or sha(data) != d['sha256']:
            raise ValueError('document alignment mismatch')
        length = len(data)-start if length is None else length
        if start < 0 or length <= 0 or start+length > len(data):
            raise ValueError('invalid range')
        s = self.by_doc[index]
        offset = d['offset'] - docs[s['first_document']]['offset'] + start
        with (self.path/s['name']).open('rb') as f:
            f.seek(offset*self.rec.size)
            raw = f.read(length*self.rec.size)
        if len(raw) != length*self.rec.size:
            raise ValueError('short read')
        rows = list(self.rec.iter_unpack(raw))
        ids = torch.tensor([r[:8] for r in rows], dtype=torch.uint8)
        p = torch.tensor([r[8:16] for r in rows], dtype=torch.float16)
        tail = torch.tensor([r[16] for r in rows], dtype=torch.float32)
        if any(len(set(r[:8])) != 8 for r in rows) or not torch.isfinite(p).all() or not torch.isfinite(tail).all() or (p<0).any() or (tail<0).any() or (tail>1).any() or (p.float().sum(-1)<=0).any():
            raise ValueError('invalid cached row')
        return CachedByteBatch(ids, p, tail)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-manifest', required=True)
    parser.add_argument('--eval-manifest', required=True)
    parser.add_argument('--out', required=True)
    kind = parser.add_mutually_exclusive_group(required=True)
    kind.add_argument('--mock', action='store_true')
    kind.add_argument('--teacher-dir')
    parser.add_argument('--max-bytes', type=int, default=500_000_000)
    parser.add_argument('--top-k', type=int, choices=[8], default=8)
    parser.add_argument('--shard-rows', type=int, default=65536)
    parser.add_argument('--max-document-bytes', type=int, default=128)
    parser.add_argument('--bos-id', type=int, help='explicit special-token document start')
    parser.add_argument('--max-context', type=int, default=256)
    parser.add_argument('--max-states', type=int, default=4096)
    parser.add_argument('--max-calls', type=int, default=100000)
    parser.add_argument('--vram-gib', type=float, default=7.5)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--preflight-only', action='store_true', help='audit corpus and report planned payload without loading teacher')
    a = parser.parse_args(argv)
    plan = corpus_plan(a.train_manifest, a.eval_manifest, a.max_bytes, a.max_document_bytes)
    if a.max_states < 1 or a.max_calls < 1:
        parser.error('positive state and call caps required')
    layout = list(groups(plan[0], a.shard_rows))
    if a.preflight_only:
        print(json.dumps(dict(plan[2], planned_shards=len(layout), planned_payload_bytes=plan[2]['count']*record(a.top_k).size), sort_keys=True))
        return
    teacher = MockBPETeacher() if a.mock else HuggingFaceCausalTeacher(a.teacher_dir, max_context=a.max_context, vram_gib=a.vram_gib, bos_id=a.bos_id)
    m = build_cache(a.out, plan, teacher, top_k=a.top_k, shard_rows=a.shard_rows, max_states=a.max_states, max_calls=a.max_calls, resume=a.resume)
    storage = sum(p.stat().st_size for p in Path(a.out).iterdir() if p.is_file())
    print(json.dumps({'count': m['count'], 'math_share': m['math_share'], 'overlap_count': 0,
                      'payload_bytes': m['payload_bytes'], 'payload_bytes_per_byte': m['payload_bytes_per_byte'],
                      'total_storage_bytes': storage, 'total_storage_bytes_per_byte': storage/m['count'],
                      'offline_forward_calls_committed': m['offline_forward_calls'], 'offline_forward_calls_this_process': teacher.forward_calls,
                      'peak_cuda_allocated_bytes': None if a.mock else torch.cuda.max_memory_allocated(0),
                      'peak_cuda_reserved_bytes': None if a.mock else torch.cuda.max_memory_reserved(0),
                      'manifest_sha256': file_sha(Path(a.out)/'manifest.json')}, sort_keys=True))


if __name__ == '__main__':
    main()
