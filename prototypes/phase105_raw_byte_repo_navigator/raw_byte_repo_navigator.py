"""Phase 105: immutable, bounded raw-byte repository snapshot (stdlib only).

Requires POSIX descriptor-relative, no-follow opens. The trusted operator must
supply a stable checkout: no concurrent directory renames or mount changes
while constructing the snapshot. Queries perform no filesystem I/O.
"""
from __future__ import annotations

import ast
import bisect
import fnmatch
import hashlib
import json
import os
import re
import stat
from pathlib import Path
from types import MappingProxyType

MAX_BYTES = 2048
EXCLUDED = frozenset({'.git', '.hg', '.svn', '__pycache__', '.pytest_cache',
                      '.venv', 'venv', 'node_modules'})

# Conservative, line-oriented discovery; not a parser or full body extent.
_FALLBACK = {
    '.c': rb'^[ \t]*(?:(?:static|inline|extern|const|unsigned|signed)\s+)*[\w*]+[ \t*]+(?P<name>[A-Za-z_]\w*)\s*\([^;\r\n]*\)\s*\{',
    '.cpp': rb'^[ \t]*(?:(?:template|static|inline|virtual|constexpr|const|unsigned|signed)\s+)*(?:class|struct|enum(?:\s+class)?|[\w:<>*&]+)[ \t*&]+(?P<name>[A-Za-z_]\w*(?:::\w+)*)\s*(?:\([^;\r\n]*\)\s*(?:const\s*)?\{|\{)',
    '.js': rb'^[ \t]*(?:(?:export|default|async)\s+)*(?:function\s*\*?\s*|class\s+|(?:const|let|var)\s+)(?P<name>[A-Za-z_$][\w$]*)\s*(?:\(|\{|extends\b|=\s*(?:async\s+)?(?:function\b|\([^\r\n]*?\)\s*=>|[\w$]+\s*=>))',
    '.rs': rb'^[ \t]*(?:pub(?:\([^\r\n)]*\))?\s+)?(?:(?:async|unsafe|const|extern)\s+)*(?:fn|struct|enum|trait|mod)\s+(?P<name>[A-Za-z_]\w*)\b',
    '.md': rb'^[ \t]{0,3}#{1,6}[ \t]+(?P<name>[^\r\n]+?)\s*#*\s*$',
}
for _alias, _ext in {'.h': '.cpp', '.hpp': '.cpp', '.cc': '.cpp', '.cxx': '.cpp',
                     '.jsx': '.js', '.mjs': '.js', '.ts': '.js', '.tsx': '.js',
                     '.markdown': '.md'}.items():
    _FALLBACK[_alias] = _FALLBACK[_ext]


def _json(value):
    return json.dumps(value, ensure_ascii=False, separators=(',', ':')).encode('utf-8')


def _int(value, low, high, name):
    if type(value) is not int or not low <= value <= high:
        raise ValueError(f'invalid {name}')
    return value


def _path(value):
    if not isinstance(value, str) or not value or '\\' in value or ':' in value or '\x00' in value:
        raise PermissionError('invalid repository-relative path')
    parts = value.split('/')
    if any(p in ('', '.', '..') or p in EXCLUDED for p in parts):
        raise PermissionError('invalid repository-relative path')
    return value


def _lines(raw):
    return [0] + [m.end() for m in re.finditer(rb'\r\n|\r|\n', raw)]


def _definitions(path, raw):
    starts = _lines(raw)
    ext = Path(path).suffix.lower()
    defs = []
    if ext == '.py':
        # Decode explicitly: non-UTF-8 encoding cookies must not reinterpret bytes.
        # BOM is rejected from Python AST indexing to avoid shifted columns.
        if raw.startswith(b'\xef\xbb\xbf'):
            return (), 'unsupported_bom'
        try:
            tree = ast.parse(raw.decode('utf-8'))
        except (SyntaxError, ValueError, RecursionError):
            return (), 'syntax_error'

        def visit(node, scope=()):
            if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                name = node.name
                kind = ('class' if isinstance(node, ast.ClassDef) else
                        'async_function' if isinstance(node, ast.AsyncFunctionDef) else 'function')
                line = min([node.lineno] + [d.lineno for d in node.decorator_list])
                if node.decorator_list:
                    while line > 1 and raw[starts[line - 1] + node.col_offset:starts[line - 1] + node.col_offset + 1] != b'@':
                        line -= 1
                start = starts[line - 1] + node.col_offset
                end = starts[node.end_lineno - 1] + node.end_col_offset
                scope = (*scope, name)
                defs.append(dict(name=name, qualified_name='.'.join(scope), kind=kind,
                                 start_byte=start, end_byte=end, start_line=line,
                                 end_line=node.end_lineno, extent='ast'))
            for child in ast.iter_child_nodes(node):
                visit(child, scope)
        try:
            visit(tree)
        except RecursionError:
            return (), 'syntax_error'
        status = 'ast'
    elif ext in _FALLBACK:
        pattern = re.compile(_FALLBACK[ext])
        for i, start in enumerate(starts):
            end = starts[i + 1] if i + 1 < len(starts) else len(raw)
            line = raw[start:end].rstrip(b'\r\n')
            m = pattern.match(line)
            if m:
                name = m.group('name').decode('utf-8').strip()
                defs.append(dict(name=name, qualified_name=name, kind='heading' if ext in ('.md', '.markdown') else 'declaration',
                                 start_byte=start, end_byte=start + len(line), start_line=i + 1,
                                 end_line=i + 1, extent='header'))
        status = 'heuristic'
    else:
        status = 'unsupported_language'
    return tuple(sorted(defs, key=lambda d: (d['start_byte'], d['end_byte'], d['qualified_name']))), status


class RawByteRepoNavigator:
    """Build once, query immutable UTF-8 bytes. All tool results are bytes.

    Metadata calls return compact UTF-8 JSON; read calls return exact raw bytes.
    Offsets are zero-based half-open; lines are one-based inclusive. Oversized
    reads raise ValueError rather than silently returning misleading spans.
    Regex is explicitly trusted-only (stdlib re has no execution deadline).
    """
    donor_forward_calls = 0

    def __init__(self, repo_root, *, max_bytes=MAX_BYTES, max_file_bytes=1 << 20,
                 max_corpus_bytes=16 << 20, max_entries=20000):
        self._max_bytes = _int(max_bytes, 128, MAX_BYTES, 'max_bytes')
        _int(max_file_bytes, 1, 1 << 30, 'max_file_bytes')
        _int(max_corpus_bytes, 1, 1 << 30, 'max_corpus_bytes')
        _int(max_entries, 1, 1000000, 'max_entries')
        if not (os.name == 'posix' and hasattr(os, 'O_NOFOLLOW') and
                hasattr(os, 'O_DIRECTORY') and os.open in os.supports_dir_fd and
                os.listdir in os.supports_fd and os.stat in os.supports_dir_fd):
            raise NotImplementedError('secure descriptor-relative snapshot unavailable')
        # Open all components, including root ancestors, without following links.
        absolute = os.path.abspath(os.fspath(repo_root))
        dir_flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
        fd = os.open('/', dir_flags)
        data, blocked, skipped = {}, set(), {}
        total = entries = 0
        try:
            for part in absolute.split('/'):
                if not part:
                    continue
                child = os.open(part, dir_flags, dir_fd=fd)
                os.close(fd)
                fd = child
            device = os.fstat(fd).st_dev

            def scan(parent, prefix=''):
                nonlocal total, entries
                for name in sorted(os.listdir(parent)):
                    entries += 1
                    if entries > max_entries:
                        raise ValueError('snapshot entry budget exceeded')
                    path = prefix + name
                    if name in EXCLUDED:
                        blocked.add(path)
                        continue
                    try:
                        _path(path)
                        path.encode('utf-8')
                    except (PermissionError, UnicodeError):
                        continue
                    info = os.stat(name, dir_fd=parent, follow_symlinks=False)
                    if info.st_dev != device or stat.S_ISLNK(info.st_mode):
                        blocked.add(path)
                    elif stat.S_ISDIR(info.st_mode):
                        child = os.open(name, dir_flags, dir_fd=parent)
                        try:
                            actual = os.fstat(child)
                            if (actual.st_dev, actual.st_ino) != (info.st_dev, info.st_ino):
                                raise PermissionError('directory changed during snapshot')
                            scan(child, path + '/')
                        finally:
                            os.close(child)
                    elif not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                        blocked.add(path)
                    elif info.st_size > max_file_bytes:
                        skipped[path] = 'file_size'
                    else:
                        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
                        with os.fdopen(os.open(name, flags, dir_fd=parent), 'rb') as stream:
                            before = os.fstat(stream.fileno())
                            if (not stat.S_ISREG(before.st_mode) or before.st_nlink != 1 or
                                (before.st_dev, before.st_ino) != (info.st_dev, info.st_ino)):
                                raise PermissionError('file changed during snapshot')
                            raw = stream.read(max_file_bytes + 1)
                            after = os.fstat(stream.fileno())
                            if (before.st_size, before.st_mtime_ns, before.st_ctime_ns) != (after.st_size, after.st_mtime_ns, after.st_ctime_ns) or after.st_nlink != 1:
                                raise PermissionError('file changed during snapshot')
                        if len(raw) > max_file_bytes or len(raw) != before.st_size:
                            raise PermissionError('file size changed during snapshot')
                        try:
                            raw.decode('utf-8', errors='strict')
                        except UnicodeDecodeError:
                            skipped[path] = 'not_utf8'
                            continue
                        if b'\x00' in raw:
                            skipped[path] = 'binary_nul'
                            continue
                        total += len(raw)
                        if total > max_corpus_bytes:
                            raise ValueError('snapshot byte budget exceeded')
                        data[path] = raw
            scan(fd)
        finally:
            os.close(fd)
        self._data = MappingProxyType(dict(sorted(data.items())))
        self._blocked = frozenset(blocked)
        self._defs = {p: _definitions(p, raw) for p, raw in self._data.items()}
        self._line_starts = {p: _lines(raw) for p, raw in self._data.items()}
        manifest = hashlib.sha256()
        for path, raw in self._data.items():
            manifest.update(_json([path, hashlib.sha256(raw).hexdigest()]) + b'\n')
        self.snapshot_sha256 = manifest.hexdigest()
        self._skipped = MappingProxyType(skipped)

    @property
    def max_bytes(self):
        return self._max_bytes

    def _get(self, path):
        path = _path(path)
        if any('/'.join(path.split('/')[:i]) in self._blocked
               for i in range(1, len(path.split('/')) + 1)):
            raise PermissionError('blocked repository path')
        if path not in self._data:
            raise FileNotFoundError('not present in UTF-8 snapshot')
        return self._data[path]

    def _page(self, rows, cursor=0, **metadata):
        _int(cursor, 0, len(rows), 'cursor')
        result = []
        def encode(next_cursor):
            return _json(dict(items=result, next_cursor=next_cursor, **metadata))
        for i in range(cursor, len(rows)):
            result.append(rows[i])
            candidate = encode(i + 1 if i + 1 < len(rows) else None)
            if len(candidate) > self.max_bytes:
                result.pop()
                if not result:
                    raise ValueError('single metadata record exceeds byte budget')
                return encode(i)
        answer = encode(None)
        if len(answer) > self.max_bytes:
            raise ValueError('metadata exceeds byte budget')
        return answer

    def list_files(self, glob='*', *, cursor=0):
        if not isinstance(glob, str) or len(glob) > 256 or '\\' in glob or ':' in glob or '\x00' in glob or glob.startswith('/') or '..' in glob.split('/'):
            raise ValueError('invalid repository glob')
        return self._page([p for p in self._data if fnmatch.fnmatchcase(p, glob)], cursor,
                          skipped_count=len(self._skipped), blocked_count=len(self._blocked))

    def list_defs(self, rel_path, *, cursor=0):
        self._get(rel_path)
        rows, status = self._defs[rel_path]
        return self._page(rows, cursor, status=status)

    def read_byte_span(self, rel_path, start_byte, end_byte):
        raw = self._get(rel_path)
        _int(start_byte, 0, len(raw), 'start_byte')
        _int(end_byte, start_byte, len(raw), 'end_byte')
        if end_byte - start_byte > self.max_bytes:
            raise ValueError('span exceeds byte budget; request smaller spans')
        return raw[start_byte:end_byte]

    def read_symbol(self, rel_path, symbol_name):
        self._get(rel_path)
        rows, _ = self._defs[rel_path]
        hits = [d for d in rows if d['qualified_name'] == symbol_name or d['name'] == symbol_name]
        if len(hits) != 1:
            raise LookupError('symbol missing or ambiguous; use exact span')
        return self.read_byte_span(rel_path, hits[0]['start_byte'], hits[0]['end_byte'])

    def grep_bytes(self, pattern, max_hits=10, *, regex=False, trusted_regex=False):
        if isinstance(pattern, str):
            pattern = pattern.encode('utf-8')
        if not isinstance(pattern, bytes) or not 1 <= len(pattern) <= 256:
            raise ValueError('pattern must be 1..256 bytes')
        _int(max_hits, 1, 10, 'max_hits')
        if regex and not trusted_regex:
            raise PermissionError('regex requires trusted operator approval')
        compiled = re.compile(pattern) if regex else None
        rows = []
        more = False
        for path, raw in self._data.items():
            def literal_spans():
                pos = 0
                while True:
                    at = raw.find(pattern, pos)
                    if at < 0:
                        return
                    yield at, at + len(pattern)
                    pos = at + len(pattern)
            spans = (m.span() for m in compiled.finditer(raw)) if compiled else literal_spans()
            for start, end in spans:
                if len(rows) == max_hits:
                    more = True
                    break
                # Clip around match start; align context to UTF-8 boundaries.
                lo, hi = max(0, start - 24), min(len(raw), start + 80)
                while lo < len(raw) and raw[lo] & 0xc0 == 0x80:
                    lo += 1
                while hi < len(raw) and raw[hi] & 0xc0 == 0x80:
                    hi -= 1
                row = dict(path=path, start_byte=start, end_byte=end,
                           line=bisect.bisect_right(self._line_starts[path], start),
                           context_start_byte=lo, context_end_byte=hi,
                           context=raw[lo:hi].decode('utf-8'))
                candidate = _json(dict(items=rows + [row], truncated=False))
                if len(candidate) > self.max_bytes:
                    more = True
                    break
                rows.append(row)
            if more:
                break
        answer = _json(dict(items=rows, truncated=more))
        if len(answer) > self.max_bytes:
            raise ValueError('metadata exceeds byte budget')
        return answer
