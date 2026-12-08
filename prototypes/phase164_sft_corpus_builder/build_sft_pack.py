#!/usr/bin/env python3
"""Phase 164: deterministic, offline raw-byte SFT pack assembly. Python 3.10+."""
from __future__ import annotations

import argparse
import ast
from collections import Counter, deque
from dataclasses import dataclass
import hashlib
import json
import math
import operator
import subprocess
import sys
from pathlib import Path
import random
import re
import shutil
import tempfile
from typing import Callable, Iterable, Iterator, Protocol

DOMAINS = ('code', 'instruction', 'logic_reasoning', 'math')
# Conservative AGENTS.md formal-content cap: even verbal logic is charged.
CAPPED = frozenset(('math', 'logic_reasoning'))
DELIMITER = b'\n\n'
NATIVE_REF = 'f2be574d721b4e677d3d2fe2eeaa585c3e0ef032'
MAX_RECORD = 256 * 1024
MAX_LINE = 2 * 1024 * 1024
STUBS = {'pass', 'todo', 'tbd', '...', 'none', 'n/a', 'not implemented', 'placeholder', 'i don\'t know'}
CODE_PLACEHOLDER_MARKERS = (
    'your implementation here',
    'your code here',
    'write your code',
    'implement this',
    'todo:',
    '# todo',
    '// todo',
    '/* todo',
    'notimplementederror',
)
_PY_SINGLELINE_STUB_RE = re.compile(
    r'(?m)^[ \t]*(?:async[ \t]+)?def[ \t]+\w+\b[^\n]*:[ \t]*(?:pass|\.\.\.)[ \t]*(?:#[^\n]*)?$'
)
_PY_MULTILINE_STUB_RE = re.compile(
    r'(?m)^([ \t]*)(?:async[ \t]+)?def[ \t]+\w+\b[^\n]*:[ \t]*(?:#[^\n]*)?\n'
    r'(?:[ \t]*(?:#[^\n]*)?\n)*'
    r'(?:[ \t]+(?:"""[\s\S]*?"""|\'\'\'[\s\S]*?\'\'\')[ \t]*\n(?:[ \t]*(?:#[^\n]*)?\n)*)?'
    r'\1[ \t]+(?:pass|\.\.\.)[ \t]*(?:#[^\n]*)?(?:\n|$)'
    r'(?!(?:\1[ \t]+\S))'
)
_FENCED_CODE_RE = re.compile(r'```[^\n`]*\n([\s\S]*?)```')


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def windows(raw: bytes, n: int) -> Iterator[bytes]:
    for i in range(len(raw) - n + 1):
        yield raw[i:i+n]


def json_load(raw):
    def invalid(value):
        raise ValueError('non-finite JSON number')
    def pairs(items):
        d = {}
        for k, v in items:
            if k in d:
                raise ValueError('duplicate JSON key')
            d[k] = v
        return d
    return json.loads(raw, parse_constant=invalid, object_pairs_hook=pairs)


class Reject(ValueError):
    pass


class Firewall:
    """Literal exact 32-byte windows, plus decoded JSONL strings/hex fields."""
    def __init__(self, paths: Iterable[Path], expected: int | None = None):
        paths = [Path(p).resolve(strict=True) for p in paths]
        if not paths or len(set(paths)) != len(paths) or (expected is not None and len(paths) != expected):
            raise ValueError('missing, duplicate or unexpected number of eval paths')
        self.blocked: set[bytes] = set()
        self.files = []
        self.paths = paths
        for p in paths:
            if not p.is_file() or p.stat().st_size < 32:
                raise ValueError(f'eval file must contain at least 32 bytes: {p.name}')
            h = hashlib.sha256()
            tail = b''
            size = 0
            with p.open('rb') as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b''):
                    h.update(chunk)
                    size += len(chunk)
                    raw = tail + chunk
                    self.blocked.update(windows(raw, 32))
                    tail = raw[-31:]
            if p.suffix.lower() in ('.jsonl', '.ndjson', '.json'):
                with p.open('rb') as f:
                    values = (json_load(line.decode('utf-8')) for line in f if line.strip()) if p.suffix.lower() != '.json' else (json_load(f.read().decode('utf-8')),)
                    found = False
                    for value in values:
                        found = True
                        self._decoded(value)
                    if not found:
                        raise ValueError('empty eval JSON')
            checksum = h.hexdigest()
            if file_sha(p) != checksum:
                raise ValueError('eval changed while indexing')
            self.files.append(dict(name=p.name, bytes=size, sha256=checksum))

    def _decoded(self, value):
        if isinstance(value, str):
            self.blocked.update(windows(value.encode('utf-8'), 32))
        elif isinstance(value, (dict,list)):
            for separators in (None, (',', ':')):
                raw = json.dumps(value, ensure_ascii=False, separators=separators, allow_nan=False).encode('utf-8')
                self.blocked.update(windows(raw,32))
        if isinstance(value, list):
            for item in value:
                self._decoded(item)
        elif isinstance(value, dict):
            for k, v in value.items():
                self._decoded(v)
                if k in ('prompt_hex', 'continuation_hex'):
                    if not isinstance(v, str):
                        raise ValueError('invalid eval hex field')
                    self.blocked.update(windows(bytes.fromhex(v), 32))
            # Native firewall additionally protects prompt/continuation adjacency.
            sides = []
            for key in ('prompt', 'continuation'):
                if isinstance(value.get(key), str):
                    sides.append(value[key].encode('utf-8'))
                elif key + '_hex' in value:
                    sides.append(bytes.fromhex(value[key + '_hex']))
            self.blocked.update(windows(b''.join(sides), 32))

    def overlaps(self, raw: bytes) -> bool:
        return any(w in self.blocked for w in windows(raw, 32))

    def verify_unchanged(self):
        for p, meta in zip(self.paths, self.files):
            if file_sha(p) != meta['sha256']:
                raise ValueError('eval file changed before publication')


@dataclass(frozen=True)
class Input:
    row: object = None
    error: str | None = None


class Adapter(Protocol):
    def records(self) -> Iterator[Input]: ...
    def provenance(self) -> dict: ...


@dataclass(frozen=True)
class JSONLAdapter:
    path: Path
    default_domain: str | None = None

    def provenance(self):
        return dict(kind='jsonl', name=self.path.name, sha256=file_sha(self.path), default_domain=self.default_domain)

    def records(self):
        with self.path.open('rb') as f:
            while line := f.readline(MAX_LINE + 1):
                if len(line) > MAX_LINE:
                    while not line.endswith(b'\n') and (line := f.readline(MAX_LINE + 1)):
                        pass
                    yield Input(error='oversize_input')
                    continue
                if not line.strip():
                    continue
                try:
                    obj = json_load(line.decode('utf-8'))
                    if not isinstance(obj, dict):
                        raise ValueError('row must be an object')
                    if self.default_domain is not None:
                        if 'domain' in obj and obj['domain'] != self.default_domain:
                            yield Input(error='domain_conflict')
                            continue
                        obj.setdefault('domain', self.default_domain)
                    yield Input(obj)
                except (ValueError, UnicodeError, RecursionError):
                    yield Input(error='malformed_input')


@dataclass(frozen=True)
class TextAdapter:
    path: Path
    domain: str
    separator: str = '\n---ANSWER---\n'

    def provenance(self):
        return dict(kind='text', name=self.path.name, sha256=file_sha(self.path), domain=self.domain, separator=self.separator)

    def records(self):
        try:
            with self.path.open('rb') as f:
                raw = f.read(MAX_RECORD + 1)
            if len(raw) > MAX_RECORD:
                yield Input(error='oversize_input')
                return
            text = raw.decode('utf-8')
            if not self.separator or text.count(self.separator) != 1:
                raise ValueError('explicit prompt/answer boundary required')
            p, a = text.split(self.separator)
            yield Input(dict(domain=self.domain, prompt=p, completion=a))
        except (ValueError, UnicodeError):
            yield Input(error='malformed_input')


@dataclass(frozen=True)
class FixtureAdapter:
    count: int = 24
    seed: int = 164

    def provenance(self):
        return dict(kind='synthetic_fixture', count=self.count, seed=self.seed)

    def records(self):
        rng = random.Random(self.seed)
        for i in range(self.count):
            x, y = rng.randrange(11, 99), rng.randrange(11, 99)
            domain = DOMAINS[i % 4]
            if domain == 'code':
                row = dict(prompt=f'Write Python function f_{i} multiplying by {x}.\n', completion=f'def f_{i}(value):\n    return value * {x}\n', language='python')
            elif domain == 'instruction':
                row = dict(prompt=f'Explain the purpose of a checksum for archive {i}.\n', completion=f'Compare the recorded digest with the computed digest of archive {i} to detect changed bytes. Case {x}-{y}.\n')
            elif domain == 'logic_reasoning':
                row = dict(prompt=f'Item {x} precedes item {y}. Which is earlier?\n', reasoning=f'The stated order places {x} before {y}.', completion=f'{x}\n')
            else:
                row = dict(prompt=f'{x}+{y}=', reasoning=f'Add {x} to {y} to obtain {x+y}.', completion=f'{x+y}\n')
            yield Input(dict(domain=domain, **row))


def field(row, names, default=None):
    present = [row[k] for k in names if k in row]
    if not present:
        return default
    if any(type(v) is not str or v != present[0] for v in present):
        raise Reject('invalid_schema')
    return present[0]


def junk(text: str) -> bool:
    t = text.strip()
    if not t or t.casefold().rstrip('.!') in STUBS or t.casefold() in STUBS:
        return True
    # Repeated suffix, including non-ASCII loops; don't penalize short valid answers.
    for width in range(1, min(128, len(t)//3) + 1):
        if width * 3 >= 24 and t.endswith(t[-width:] * 3):
            return True
    if len(t) >= 64:
        freq = Counter(t)
        entropy = -sum((n/len(t))*math.log2(n/len(t)) for n in freq.values())
        if entropy < 1.5 or max(freq.values()) * 10 > 9 * len(t):
            return True
    return False


def stub_stmt(node):
    return (isinstance(node, ast.Pass) or
            isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and
            (node.value.value is Ellipsis or isinstance(node.value.value, str)) or
            isinstance(node, ast.Raise) and isinstance(node.exc, (ast.Name, ast.Call)) and
            ((isinstance(node.exc, ast.Name) and node.exc.id == 'NotImplementedError') or
             (isinstance(node.exc, ast.Call) and isinstance(node.exc.func, ast.Name) and node.exc.func.id == 'NotImplementedError')))


def check_python(code: str):
    try:
        tree = ast.parse(code)
        # AST parse alone accepts e.g. a top-level return; compile checks context, not execution.
        compile(tree, '<candidate>', 'exec')
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        raise Reject('python_syntax') from None
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.body or all(stub_stmt(s) for s in node.body):
                raise Reject('python_stub')
    return tree


def _has_python_stub_ast(snippet: str) -> bool:
    try:
        tree = ast.parse(snippet)
    except (SyntaxError, ValueError, RecursionError, OverflowError):
        return False
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if not node.body or all(stub_stmt(s) for s in node.body):
                return True
    return False


def check_code_stubs(code: str) -> None:
    """Reject placeholder markers and pass/...-only function bodies across ALL code languages."""
    lowered = code.casefold()
    if any(marker in lowered for marker in CODE_PLACEHOLDER_MARKERS):
        raise Reject('code_stub')
    if _PY_SINGLELINE_STUB_RE.search(code) or _PY_MULTILINE_STUB_RE.search(code):
        raise Reject('code_stub')
    if _has_python_stub_ast(code):
        raise Reject('code_stub')
    for match in _FENCED_CODE_RE.finditer(code):
        if _has_python_stub_ast(match.group(1)):
            raise Reject('code_stub')


# Contract: only an owner-provided, genuinely OS-isolated verifier may be wired here.
# The builder never calls exec/eval, launches a shell, or claims subprocess isolation.
Verifier = Callable[[str, object], bool]


# A small total-ish interpreter, not an eval/exec sandbox. Candidate AST is data.
# Only bounded signed integers and booleans, one pure return-expression function.
# Unsupported code is rejected rather than running it with Python privileges.
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
       ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
       ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
       ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge}


def bounded_value(value):
    if type(value) not in (int, bool) or abs(value) > 10**12:
        raise ValueError('unsupported value')
    return value


def pure_verify(code, tests):
    tree = ast.parse(code)
    if sum(1 for _ in ast.walk(tree)) > 512:
        return False
    functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    asserts = [n for n in tree.body if isinstance(n, ast.Assert)]
    if len(functions) != 1 or len(functions)+len(asserts) != len(tree.body):
        return False
    fn = functions[0]
    args = fn.args
    if (fn.decorator_list or fn.returns or args.posonlyargs or args.kwonlyargs or
            args.vararg or args.kwarg or args.defaults or
            any(a.annotation for a in args.args) or len(args.args) > 12 or
            len(fn.body) != 1 or not isinstance(fn.body[0], ast.Return)):
        return False
    names = [a.arg for a in args.args]
    fuel = 4096

    def expr(node, env, allow_call=False):
        nonlocal fuel
        fuel -= 1
        if fuel < 0:
            raise ValueError('interpreter budget exceeded')
        if isinstance(node, ast.Constant):
            return bounded_value(node.value)
        if isinstance(node, ast.Name) and node.id in env:
            return env[node.id]
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            return bounded_value(OPS[type(node.op)](expr(node.left, env, allow_call), expr(node.right, env, allow_call)))
        if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub, ast.Not):
            v = expr(node.operand, env, allow_call)
            return bounded_value({ast.UAdd:operator.pos, ast.USub:operator.neg, ast.Not:operator.not_}[type(node.op)](v))
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in OPS:
            return bounded_value(OPS[type(node.ops[0])](expr(node.left, env, allow_call), expr(node.comparators[0], env, allow_call)))
        if isinstance(node, ast.IfExp):
            return expr(node.body if expr(node.test,env,allow_call) else node.orelse, env, allow_call)
        if allow_call and isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == fn.name and not node.keywords:
            return invoke([expr(a,env,False) for a in node.args])
        raise ValueError('unsupported expression')

    def invoke(values):
        if len(values) != len(names):
            raise ValueError('wrong argument count')
        return expr(fn.body[0].value, dict(zip(names, map(bounded_value, values))))

    # Validate every branch even if a test does not visit it. No attributes, calls,
    # imports, containers, comprehensions, assignment or arbitrary builtins.
    allowed = (ast.Expression, ast.Constant, ast.Name, ast.Load, ast.BinOp,
               ast.UnaryOp, ast.Compare, ast.IfExp, ast.UAdd, ast.USub, ast.Not, *OPS)
    if any(not isinstance(n, allowed) for n in ast.walk(fn.body[0].value)):
        return False
    tests = [] if tests is None else tests
    if not isinstance(tests, list) or len(tests) > 64 or len(asserts) > 64 or not (tests or asserts):
        return False
    for test in tests:
        if not isinstance(test, dict) or set(test) != {'args','expected'} or not isinstance(test['args'], list):
            return False
        actual = invoke(test['args'])
        expected = bounded_value(test['expected'])
        if type(actual) is not type(expected) or actual != expected:
            return False
    return all(expr(a.test, {}, True) is True for a in asserts)


def restricted_verify(code, tests, *, timeout=2.0):
    """Timeout-bounded child runs our interpreter, never candidate Python code.

    Process separation is not claimed to be an OS security sandbox. Arbitrary
    candidate execution requires an independently qualified sandbox hook.
    """
    try:
        payload = json.dumps({'code': code, 'tests': tests}, allow_nan=False).encode()
        if len(payload) > MAX_LINE or not 0 < timeout <= 10:
            return False
        with tempfile.TemporaryDirectory(prefix='phase164-verify-') as cwd:
            result = subprocess.run([sys.executable, '-I', '-B', str(Path(__file__).resolve()), '--_verify-worker'],
                                    input=payload, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                    cwd=cwd, timeout=timeout, check=False)
        return result.returncode == 0 and result.stdout == b'PASS\n'
    except (OSError, ValueError, TypeError, RecursionError, subprocess.TimeoutExpired):
        return False


def worker():
    try:
        raw = sys.stdin.buffer.read(MAX_LINE+1)
        if len(raw) > MAX_LINE:
            return 1
        data = json_load(raw)
        if pure_verify(data['code'], data['tests']):
            sys.stdout.write('PASS\n')
            return 0
    except (ValueError, TypeError, KeyError, SyntaxError, ArithmeticError, RecursionError, AttributeError):
        pass
    return 1


@dataclass(frozen=True)
class Candidate:
    domain: str
    raw: bytes
    answer: bytes


def normalize(row, verifier: Verifier | None = None, verification: Counter | None = None) -> Candidate:
    if not isinstance(row, dict) or row.get('domain') not in DOMAINS:
        raise Reject('invalid_domain')
    domain = row['domain']
    p = field(row, ('prompt', 'instruction', 'task_prompt'))
    a = field(row, ('completion', 'response', 'output', 'answer', 'continuation'))
    reasoning = field(row, ('reasoning', 'steps'))
    if p is None or not p.strip():
        raise Reject('empty_prompt')
    if a is None or not a.strip():
        raise Reject('empty_output')
    if row.get('truncated') is True or row.get('finish_reason') in ('length', 'max_tokens', 'max_bytes', 'truncated'):
        raise Reject('truncated')
    try:
        if len(p.encode()) + len(a.encode()) + len((reasoning or '').encode()) > MAX_RECORD:
            raise Reject('oversize_record')
    except UnicodeError:
        raise Reject('invalid_utf8') from None
    if '\x00' in p+a+(reasoning or ''):
        raise Reject('invalid_utf8')
    if domain in CAPPED:
        if a.startswith('<think>'):
            if reasoning is not None:
                raise Reject('reasoning_format')
            match = re.fullmatch(r'<think>(.*?)</think>\n(.*)', a, re.S)
            if not match:
                raise Reject('reasoning_format')
            reasoning, a = match.groups()
        if not reasoning or junk(reasoning) or len(reasoning.strip()) < 8 or '<think>' in reasoning or '</think>' in reasoning:
            raise Reject('reasoning_format')
        if len(a.strip().splitlines()) != 1 or '<think>' in a or '</think>' in a:
            raise Reject('final_answer_format')
    elif reasoning is not None:
        raise Reject('unexpected_reasoning')
    if junk(a):
        raise Reject('low_signal_output')
    if (domain != 'code' and a.rstrip().endswith('...')) or a.count('```') % 2:
        raise Reject('truncated')
    if domain == 'code':
        lang = row.get('language', 'python')
        if type(lang) is not str or not lang.strip():
            raise Reject('invalid_schema')
        if lang.lower() in ('python', 'py', 'python3'):
            mode = row.get('code_mode', 'completion')
            if mode not in ('completion', 'continuation'):
                raise Reject('invalid_schema')
            code = p+a if mode == 'continuation' else a
            # Preserve original bytes; no invented fences or wrapper stripping.
            tree = check_python(code)
            check_code_stubs(a)
            if 'tests' in row and 'assertions' in row and row['tests'] != row['assertions']:
                raise Reject('invalid_schema')
            tests = row.get('tests', row.get('assertions'))
            has_tests = tests is not None or any(isinstance(n, ast.Assert) for n in ast.walk(tree))
            if has_tests:
                if verifier is None:
                    if verification is not None: verification['not_executed'] += 1
                else:
                    try:
                        passed = verifier(code, tests) is True
                    except Exception:
                        passed = False
                    if verification is not None: verification['passed' if passed else 'failed'] += 1
                    if not passed:
                        raise Reject('verification_failed')
        else:
            check_code_stubs(a)
            if a.rstrip().endswith('...'):
                raise Reject('truncated')
            if verification is not None:
                verification['non_python_unverified'] += 1
    # Native source: scratchpad(steps, answer) then prompt + answer + DELIMITER.
    completion = f'<think>{reasoning}</think>\n{a}' if domain in CAPPED else a
    raw = (p+completion).encode('utf-8') + DELIMITER
    if len(raw) > MAX_RECORD:
        raise Reject('oversize_record')
    return Candidate(domain, raw, completion.encode('utf-8'))


def anchors(raw: bytes) -> set[bytes]:
    """Winnowing: exact 64-byte shingles, minimum rolling hash per 64 positions.

    At least one common selected shingle for shared runs >=127 bytes (ties use
    rightmost). Shorter overlaps may be missed; hash collisions never imply equality.
    """
    if len(raw) < 64:
        return set()
    mask = (1 << 64) - 1
    factor = pow(257, 63, 1 << 64)
    h = 0
    for byte in raw[:64]:
        h = (h*257 + byte + 1) & mask
    q = deque()
    selected = set()
    last = -1
    for i in range(len(raw)-63):
        if i:
            h = ((h-(raw[i-1]+1)*factor)*257+raw[i+63]+1) & mask
        while q and q[-1][0] >= h:
            q.pop()
        q.append((h, i))
        while q[0][1] <= i-64:
            q.popleft()
        if i >= 63 and q[0][1] != last:
            last = q[0][1]
            selected.add(raw[last:last+64])
    if len(raw) < 127:
        i = q[0][1]
        selected.add(raw[i:i+64])
    return selected


class Shards:
    def __init__(self, directory: Path, limit: int):
        self.directory, self.limit = directory, limit
        self.files = []
        self.buf = bytearray()

    def flush(self):
        if self.buf:
            name = f'shard-{len(self.files):05d}.bin'
            raw = bytes(self.buf)
            (self.directory/name).write_bytes(raw)
            self.files.append(dict(name=name, bytes=len(raw), sha256=sha(raw)))
            self.buf.clear()

    def add(self, raw):
        if len(raw) > self.limit:
            raise Reject('record_exceeds_shard')
        if len(self.buf)+len(raw) > self.limit:
            self.flush()
        self.buf.extend(raw)


def spool_write(f, c):
    # Private temporary file, not executable serialization.
    f.write(json.dumps([c.domain, c.raw.hex(), c.answer.hex()], separators=(',', ':')).encode()+b'\n')


def spool_read(f):
    f.seek(0)
    for line in f:
        d, raw, answer = json.loads(line)
        yield Candidate(d, bytes.fromhex(raw), bytes.fromhex(answer))


def build(adapters: Iterable[Adapter], eval_paths: Iterable[Path], output: Path, *,
          max_bytes=150_000_000, min_bytes=100_000_000, shard_bytes=8_000_000,
          expected_eval_files=None, context=1024, batch=8, grad_accum=1,
          verifier: Verifier | None = None) -> dict:
    if not (0 < min_bytes <= max_bytes and shard_bytes > 0 and context > 0 and batch > 0 and grad_accum > 0):
        raise ValueError('invalid byte or training geometry budget')
    output = Path(output)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    adapters = list(adapters)
    if not adapters:
        raise ValueError('no input adapters')
    fw = Firewall(eval_paths, expected_eval_files)
    sources = [a.provenance() for a in adapters]
    if any(s.get('kind') == 'synthetic_fixture' for s in sources) and not all(s.get('kind') == 'synthetic_fixture' for s in sources):
        raise ValueError('do not mix synthetic fixtures with production inputs')
    output.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix='.phase164-', dir=output.parent))
    counts, reasons, verification = Counter(), Counter(), Counter()
    totals = dict.fromkeys(DOMAINS, 0)
    accepted = dict.fromkeys(DOMAINS, 0)
    seen_hash, seen_anchors = set(), set()
    total = 0
    tail = b''
    stream = hashlib.sha256()
    shards = Shards(staging, shard_bytes)

    def admit(c, ceiling):
        nonlocal total, tail
        n = len(c.raw)
        if n > shard_bytes:
            raise Reject('record_exceeds_shard')
        if total+n > ceiling:
            raise Reject('target_capacity')
        capped = sum(totals[d] for d in CAPPED)
        if c.domain in CAPPED and 100*(capped+n) > 15*(total+n):
            raise Reject('math_formal_budget')
        # Scan stream boundaries too, including across shard rollover.
        if fw.overlaps(tail+c.raw):
            raise Reject('eval_overlap')
        h = sha(c.raw)
        if h in seen_hash:
            raise Reject('exact_duplicate')
        fprints = anchors(c.answer)
        if fprints & seen_anchors:
            raise Reject('near_duplicate_64byte')
        shards.add(c.raw)
        seen_hash.add(h)
        seen_anchors.update(fprints)
        totals[c.domain] += n
        accepted[c.domain] += 1
        total += n
        tail = (tail+c.raw)[-31:]
        stream.update(c.raw)

    def select(c, ceiling):
        try:
            admit(c, ceiling)
        except Reject as e:
            reasons[str(e)] += 1

    try:
        # Reserve space for capped content, then fill unused capacity with deferred
        # non-math records. No input-order starvation of math from early arrival.
        nonmath_ceiling = max_bytes - (max_bytes*15//100)
        with tempfile.TemporaryFile() as capped_spool, tempfile.TemporaryFile() as extra_spool:
            for adapter in adapters:
                for item in adapter.records():
                    counts['input'] += 1
                    try:
                        if item.error:
                            raise Reject(item.error)
                        c = normalize(item.row, None, verification if verifier is None else None)
                        if fw.overlaps(c.raw):
                            raise Reject('eval_overlap')
                        if verifier is not None:
                            c = normalize(item.row, verifier, verification)
                        if c.domain in CAPPED:
                            spool_write(capped_spool, c)
                        elif total+len(c.raw) > nonmath_ceiling:
                            spool_write(extra_spool, c)
                        else:
                            admit(c, nonmath_ceiling)
                    except Reject as e:
                        reasons[str(e)] += 1
            for c in spool_read(capped_spool):
                select(c, max_bytes)
            for c in spool_read(extra_spool):
                select(c, max_bytes)
        if total < min_bytes:
            raise ValueError(f'accepted {total} bytes, below required minimum {min_bytes}; rejected={dict(reasons)}')
        if 100*sum(totals[d] for d in CAPPED) > 15*total:
            raise RuntimeError('formal/math budget invariant violated')
        shards.flush()
        # Independent readback, including concatenation boundaries.
        tail = b''
        reread = hashlib.sha256()
        size = 0
        for meta in shards.files:
            raw = (staging/meta['name']).read_bytes()
            raw.decode('utf-8', errors='strict')
            if sha(raw) != meta['sha256'] or len(raw) != meta['bytes'] or fw.overlaps(tail+raw):
                raise RuntimeError('shard readback/firewall failed')
            size += len(raw)
            reread.update(raw)
            tail = (tail+raw)[-31:]
        fw.verify_unchanged()
        if [a.provenance() for a in adapters] != sources:
            raise ValueError('source changed during build')
        if size != total or reread.hexdigest() != stream.hexdigest() or counts['input'] != sum(accepted.values())+sum(reasons.values()):
            raise RuntimeError('audit accounting mismatch')
        # Conservative whole-step floor on raw next-byte positions; actual sampling,
        # warm-start context, loss masks and trainer epoch schedule must be checked.
        per_step = context*batch*grad_accum
        steps = (3*max(0,total-1))//(2*per_step)
        manifest = dict(schema='nexus-phase164-sft-pack-v1', native_ref=NATIVE_REF,
                        format='prompt+completion+LF+LF', total_raw_bytes=total,
                        domain_raw_bytes=totals, domain_shares={d: totals[d]/total for d in DOMAINS},
                        math_share=totals['math']/total, math_formal_share=sum(totals[d] for d in CAPPED)/total,
                        input_records=counts['input'], accepted_records=accepted,
                        rejection_reasons=dict(sorted(reasons.items())), verification=dict(sorted(verification.items())),
                        eval_files=fw.files, eval_32byte_overlaps=0, eval_index_unique_windows=len(fw.blocked),
                        sources=sources, shards=shards.files, stream_sha256=stream.hexdigest(),
                        max_bytes=max_bytes, min_bytes=min_bytes, shard_bytes=shard_bytes,
                        donor_forward_calls=0, candidate_python_execution_by_builder=0,
                        verification_mode=('restricted_interpreter' if verifier is restricted_verify else 'external_hook' if verifier else 'static_only'),
                        synthetic_fixture=any(s.get('kind')=='synthetic_fixture' for s in sources),
                        recommended_1_5_epoch_steps=dict(optimizer_steps_floor=steps, context=context, batch=batch,
                            grad_accum=grad_accum, nominal_bytes_per_step=per_step, live_geometry_verified=False))
        (staging/'manifest.json').write_bytes((json.dumps(manifest, ensure_ascii=False, sort_keys=True, indent=2)+'\n').encode('utf-8'))
        if output.exists() or output.is_symlink():
            raise FileExistsError(output)
        # Single-writer local directory publication. Never overwrite an existing pack.
        staging.rename(output)
        return manifest
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--jsonl', action='append', type=Path, default=[], help='local JSONL or exported Parquet JSONL; repeatable')
    p.add_argument('--text', action='append', default=[], metavar='DOMAIN=PATH')
    p.add_argument('--text-separator', default='\n---ANSWER---\n')
    p.add_argument('--fixture-count', type=int, default=0, help='synthetic qualification only')
    p.add_argument('--seed', type=int, default=164)
    p.add_argument('--eval', action='append', type=Path, required=True)
    p.add_argument('--expected-eval-files', type=int, default=8)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--min-bytes', type=int, default=100_000_000)
    p.add_argument('--max-bytes', type=int, default=150_000_000)
    p.add_argument('--shard-bytes', type=int, default=8_000_000)
    p.add_argument('--verify-restricted', action='store_true', help='verify supported pure integer functions with tests in a bounded interpreter child')
    p.add_argument('--context', type=int, default=1024)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--grad-accum', type=int, default=1)
    args = p.parse_args(argv)
    adapters = [JSONLAdapter(path) for path in args.jsonl]
    try:
        for spec in args.text:
            domain, path = spec.split('=', 1)
            if domain not in DOMAINS:
                raise ValueError('unknown text domain')
            adapters.append(TextAdapter(Path(path), domain, args.text_separator))
        if args.fixture_count < 0:
            raise ValueError('negative fixture count')
        if args.fixture_count:
            if adapters:
                raise ValueError('do not mix synthetic fixtures with production inputs')
            adapters.append(FixtureAdapter(args.fixture_count,args.seed))
        m = build(adapters,args.eval,args.out,max_bytes=args.max_bytes,min_bytes=args.min_bytes,
                  shard_bytes=args.shard_bytes,expected_eval_files=args.expected_eval_files,
                  context=args.context,batch=args.batch,grad_accum=args.grad_accum,
                  verifier=restricted_verify if args.verify_restricted else None)
    except (OSError, ValueError, RuntimeError, RecursionError) as e:
        p.exit(2, f'Phase 164 rejected: {e}\n')
    print(json.dumps(m, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(worker() if sys.argv[1:] == ['--_verify-worker'] else main())
