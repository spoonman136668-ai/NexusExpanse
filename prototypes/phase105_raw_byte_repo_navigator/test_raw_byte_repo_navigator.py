import json
import os
import time
from pathlib import Path

import pytest

from raw_byte_repo_navigator import RawByteRepoNavigator, MAX_BYTES

pytestmark = pytest.mark.skipif(os.name != 'posix', reason='secure POSIX snapshot only')


def put(root, name, data):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode('utf-8'))
    return path


def unpack(result):
    assert isinstance(result, bytes) and len(result) <= MAX_BYTES
    return json.loads(result)


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / 'repo'
    root.mkdir()
    put(root, 'pkg/core.py', '# café 😃\r\nclass Engine:\r\n    @decorator\r\n    async def run(self):\r\n        return "é🚀"\r\n\r\ndef helper(): return "λ"\r\n')
    put(root, 'pkg/other.py', 'def run():\n    return 42\n')
    put(root, 'src/main.c', 'int compute(int a) { return a; }\n')
    put(root, 'src/main.cpp', 'class Device {\n};\nint process(int n) { return n; }\n')
    put(root, 'src/main.js', 'export async function fetchData() { }\nconst value = (x) => x;\n')
    put(root, 'src/main.rs', 'pub async fn decode() {}\nstruct State {}\n')
    put(root, 'README.md', '# Résumé\n## Usage\n')
    return root


def test_ast_exact_utf8_crlf(repo):
    nav = RawByteRepoNavigator(repo)
    raw = (repo / 'pkg/core.py').read_bytes()
    defs = unpack(nav.list_defs('pkg/core.py'))
    assert defs['status'] == 'ast'
    assert [d['qualified_name'] for d in defs['items']] == ['Engine', 'Engine.run', 'helper']
    run = defs['items'][1]
    expected = '@decorator\r\n    async def run(self):\r\n        return "é🚀"'.encode()
    assert (run['start_line'], run['end_line']) == (3, 5)
    assert run['start_byte'] == raw.index(b'@decorator')
    assert run['end_byte'] == run['start_byte'] + len(expected)
    assert nav.read_symbol('pkg/core.py', 'Engine.run') == expected
    assert nav.read_byte_span('pkg/core.py', run['start_byte'], run['end_byte']) == expected
    assert nav.read_symbol('pkg/core.py', 'helper') == 'def helper(): return "λ"'.encode()
    pos = raw.index('🚀'.encode())
    assert nav.read_byte_span('pkg/core.py', pos + 1, pos + 3) == raw[pos + 1:pos + 3]
    assert nav.donor_forward_calls == 0


@pytest.mark.parametrize('path,names', [
    ('src/main.c', ['compute']), ('src/main.cpp', ['Device', 'process']),
    ('src/main.js', ['fetchData', 'value']), ('src/main.rs', ['decode', 'State']),
    ('README.md', ['Résumé', 'Usage'])])
def test_fallback(repo, path, names):
    nav = RawByteRepoNavigator(repo)
    result = unpack(nav.list_defs(path))
    assert result['status'] == 'heuristic'
    assert [d['name'] for d in result['items']] == names
    raw = (repo / path).read_bytes()
    for d in result['items']:
        assert d['extent'] == 'header'
        assert nav.read_symbol(path, d['name']) == raw[d['start_byte']:d['end_byte']]


def test_multiline_decorator_and_duplicate(repo):
    path = 'dup.py'
    raw = b'@(\n    decorate\n)\ndef f(): pass\nclass A:\n    def f(self): pass\nclass B:\n    def f(self): pass\n'
    put(repo, path, raw)
    nav = RawByteRepoNavigator(repo)
    assert unpack(nav.list_defs(path))['items'][0]['start_byte'] == 0
    with pytest.raises(LookupError):
        nav.read_symbol(path, 'f')
    assert nav.read_symbol(path, 'A.f') == b'def f(self): pass'


@pytest.mark.parametrize('path', ['../secret', '/etc/passwd', 'pkg/../../secret',
    'pkg/../core.py', 'C:/secret', 'C:\\secret', 'pkg\\core.py', 'pkg//core.py',
    'pkg/./core.py', '.git/config', '\x00', ''])
def test_traversal(repo, path):
    nav = RawByteRepoNavigator(repo)
    for query in (lambda: nav.list_defs(path), lambda: nav.read_symbol(path, 'run'),
                  lambda: nav.read_byte_span(path, 0, 1)):
        with pytest.raises(PermissionError):
            query()


def test_symlink_hardlink_and_special_files(repo):
    outside = put(repo.parent, 'outside/secret.py', 'SECRET_105')
    (repo / 'escape.py').symlink_to(outside)
    (repo / 'escape_dir').symlink_to(outside.parent, target_is_directory=True)
    (repo / 'internal.py').symlink_to(repo / 'pkg/core.py')
    os.link(outside, repo / 'hard.py')
    os.mkfifo(repo / 'fifo')
    nav = RawByteRepoNavigator(repo)
    for path in ['escape.py', 'escape_dir/secret.py', 'internal.py', 'hard.py', 'fifo']:
        with pytest.raises(PermissionError):
            nav.read_byte_span(path, 0, 1)
    assert unpack(nav.grep_bytes(b'SECRET_105'))['items'] == []
    assert not any('escape' in p for p in unpack(nav.list_files())['items'])
    root_link = repo.parent / 'root_link'
    root_link.symlink_to(repo, target_is_directory=True)
    with pytest.raises(OSError):
        RawByteRepoNavigator(root_link)


def test_snapshot_no_live_reads(repo, monkeypatch):
    path = repo / 'pkg/other.py'
    old = path.read_bytes()
    nav = RawByteRepoNavigator(repo)
    path.unlink()
    path.symlink_to(put(repo.parent, 'outside.py', 'OUTSIDE'))
    def deny(*args, **kwargs):
        raise AssertionError('query attempted filesystem read')
    monkeypatch.setattr(os, 'open', deny)
    assert nav.read_byte_span('pkg/other.py', 0, len(old)) == old
    assert unpack(nav.grep_bytes('OUTSIDE'))['items'] == []
    assert unpack(nav.list_defs('pkg/other.py'))['items'][0]['name'] == 'run'


def test_caps_and_pagination(repo):
    put(repo, 'large.py', 'def big():\n    return "' + 'a'*3000 + '"\n')
    for i in range(100):
        put(repo, f'many/file_{i:03d}_é_{"x"*20}.py', f'def f{i}(): pass\n')
    put(repo, 'many.py', ''.join(f'def fn{i}(): pass\n' for i in range(70)))
    nav = RawByteRepoNavigator(repo)
    assert len(nav.read_byte_span('large.py', 0, 2048)) == 2048
    for fn in (lambda: nav.read_byte_span('large.py', 0, 2049),
               lambda: nav.read_symbol('large.py', 'big')):
        with pytest.raises(ValueError): fn()
    for fn, expected in [(lambda c: nav.list_files('many/*.py', cursor=c), 100),
                         (lambda c: nav.list_defs('many.py', cursor=c), 70)]:
        cursor, rows = 0, []
        while cursor is not None:
            page = unpack(fn(cursor))
            rows.extend(page['items'])
            cursor = page['next_cursor']
        assert len(rows) == expected
    assert unpack(nav.grep_bytes('def'))['truncated']
    assert len(unpack(nav.grep_bytes('def'))['items']) <= 10
    for cap in [2049, 0, True]:
        with pytest.raises(ValueError): RawByteRepoNavigator(repo, max_bytes=cap)
    for start, end in [(-1, 1), (2, 1), (0, 99999), (True, 1)]:
        with pytest.raises(ValueError): nav.read_byte_span('large.py', start, end)


def test_grep_exact_regex_context(repo):
    nav = RawByteRepoNavigator(repo)
    for pattern, kwargs in [('é🚀', {}), (rb'return\s+42', {'regex': True, 'trusted_regex': True})]:
        result = unpack(nav.grep_bytes(pattern, **kwargs))
        assert len(result['items']) == 1
        hit = result['items'][0]
        raw = (repo / hit['path']).read_bytes()
        assert hit['context'].encode() == raw[hit['context_start_byte']:hit['context_end_byte']]
        assert raw[hit['start_byte']:hit['end_byte']] == ('é🚀'.encode() if isinstance(pattern, str) else b'return 42')
    with pytest.raises(PermissionError): nav.grep_bytes(b'(a+)+$', regex=True)
    with pytest.raises(ValueError): nav.grep_bytes(b'')
    with pytest.raises(ValueError): nav.grep_bytes(b'x', max_hits=11)


def test_invalid_files_and_budget(repo):
    put(repo, 'bad.py', b'\xff')
    put(repo, 'nul.txt', b'abc\0')
    put(repo, 'syntax.py', 'def broken(')
    put(repo, 'big.txt', 'x'*3000)
    nav = RawByteRepoNavigator(repo, max_file_bytes=2048)
    assert unpack(nav.list_files())['skipped_count'] == 3
    assert unpack(nav.list_defs('syntax.py'))['status'] == 'syntax_error'
    with pytest.raises(ValueError): RawByteRepoNavigator(repo, max_corpus_bytes=1)
    with pytest.raises(ValueError): RawByteRepoNavigator(repo, max_entries=1)


def test_determinism(repo):
    a, b = RawByteRepoNavigator(repo), RawByteRepoNavigator(repo)
    assert a.snapshot_sha256 == b.snapshot_sha256
    for x, y in [(a.list_files(), b.list_files()), (a.list_defs('pkg/core.py'), b.list_defs('pkg/core.py')),
                 (a.grep_bytes('return'), b.grep_bytes('return'))]:
        assert x == y
    put(repo, 'new.py', 'def new(): pass')
    assert RawByteRepoNavigator(repo).snapshot_sha256 != a.snapshot_sha256


def test_warm_latency(repo):
    # Fixed small repository fixture; full repository and GPU qualification separate.
    for i in range(200):
        put(repo, f'bench/{i:03}.py', ('# filler text\n'*40) + f'def item{i}(): return {i}\n')
    nav = RawByteRepoNavigator(repo)
    queries = [lambda: nav.list_files('bench/*.py'), lambda: nav.list_defs('pkg/core.py'),
               lambda: nav.read_symbol('pkg/core.py', 'helper'), lambda: nav.read_byte_span('pkg/core.py', 0, 32),
               lambda: nav.grep_bytes('unlikely_to_exist_105'), lambda: nav.grep_bytes(rb'item199\(', regex=True, trusted_regex=True)]
    timings = []
    for query in queries:
        query()
        samples = []
        for _ in range(20):
            start = time.perf_counter_ns(); result = query(); elapsed = (time.perf_counter_ns()-start)/1e6
            assert len(result) <= MAX_BYTES
            samples.append(elapsed)
        p95 = sorted(samples)[18]
        timings.append(p95)
        assert p95 < 50, samples
    print('warm p95 ms by operation:', ', '.join(f'{v:.4f}' for v in timings))


def test_unsupported_secure_open_fails_closed(repo, monkeypatch):
    monkeypatch.setattr(os, 'supports_dir_fd', set())
    with pytest.raises(NotImplementedError):
        RawByteRepoNavigator(repo)
