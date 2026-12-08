"""Phase 162: dependency-free HTTP transport for a raw-byte backend."""
from abc import ABC, abstractmethod
import argparse
import codecs
from contextlib import contextmanager, closing
from dataclasses import dataclass
from decimal import Decimal
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib
import sys
import ipaddress
import json
import math
from pathlib import Path
import threading
import time
import uuid

MAX_BODY = 1 << 20
MAX_OUTPUT = 65536
MAX_STOPS = 16


class APIError(Exception):
    def __init__(self, status, message):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class ModelInfo:
    model: str
    snapshot_sha: str | None = None
    bytes_per_sec: float | None = None
    mock: bool = False
    storage_dtype: str | None = None
    compute_dtype: str | None = None
    device: str | None = None
    donor_forward_calls: int | None = None


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 1.0
    seed: int | None = None
    dola_layer: int | None = None
    adaptive_minp: bool = False
    radix_cache: bool = False
    grammar_mode: str | None = None


@dataclass(frozen=True)
class SurgeryCandidate:
    baseline_bpb: float
    candidate_bpb: float
    commit: object  # callable; commits staged candidate atomically
    rejection: str | None = None


class NexusBackend(ABC):
    """Trusted local adapter. All calls are serialized by the bridge.

    Generation yields bytes chunks or byte IDs, never token IDs. It must not
    modify weights, execute donors or retain cross-request generation state.
    A generator must release request-local resources when closed.
    """
    @abstractmethod
    def model_info(self) -> ModelInfo:
        raise NotImplementedError

    def format_prompt(self, messages):
        # JSON strings prevent content from forging role delimiters on new lines.
        return (''.join(f'<|{m["role"]}|>\n' +
                        json.dumps(m['content'], ensure_ascii=False).replace('<', '\\u003c') + '\n'
                        for m in messages) + '<|assistant|>\n').encode('utf-8')

    def validate_sampling(self, cfg):
        if cfg.dola_layer is not None or cfg.adaptive_minp or cfg.radix_cache or cfg.grammar_mode is not None:
            raise APIError(400, 'Requested Nexus extension is not supported by this backend')

    @abstractmethod
    def generate_stream(self, prompt_bytes, max_bytes, sampling_cfg):
        raise NotImplementedError

    @contextmanager
    def apply_surgery(self, edits):
        # Stage in isolation, evaluate fixed fw128, yield SurgeryCandidate.
        # On rejection/exception roll back; commit() must be atomic. No mutation
        # before validation may be visible to inference. No caller-supplied BPB.
        raise APIError(501, 'Surgery is not implemented by this backend')
        yield  # pragma: no cover


class MockRawByteBackend(NexusBackend):
    def __init__(self, response='Nexus mock: 😀 中文\nprint("hello")\n'.encode('utf-8')):
        self.response = response
        self.edits = []

    def model_info(self):
        return ModelInfo('nexus-mock', mock=True)

    def validate_sampling(self, cfg):
        pass  # All knobs accepted for transport testing only.

    def generate_stream(self, prompt_bytes, max_bytes, sampling_cfg):
        yield from self.response[:max_bytes]

    @contextmanager
    def apply_surgery(self, edits):
        # Synthetic receipt; changes mock metadata, never model weights.
        staged = self.edits + edits
        def commit():
            self.edits = staged
        yield SurgeryCandidate(1.0, 1.005, commit)


class NativeHTTPBackend(NexusBackend):
    """Convert the verified native adapter ABI to the Phase 162 HTTP ABI."""
    def __init__(self, native):
        self.native = native

    def model_info(self):
        info = self.native.model_info()
        if info['donor_forward_calls'] != 0:
            raise RuntimeError('Native donor execution')
        return ModelInfo(info['id'], info['snapshot_sha256'], storage_dtype=info['snapshot_quant'].upper(),
                         compute_dtype=info['decode_dtype'].upper(), device=info['device'],
                         donor_forward_calls=info['donor_forward_calls'])

    def format_prompt(self, messages):
        try:
            return self.native.format_prompt(messages)
        except (ValueError, UnicodeError) as exc:
            raise APIError(400, str(exc)) from exc

    def _sampling(self, cfg):
        if cfg.adaptive_minp or cfg.radix_cache or cfg.grammar_mode is not None:
            raise APIError(400, 'Unsupported native sampling extension')
        values = {'temperature': cfg.temperature}
        if cfg.seed is not None:
            values['seed'] = cfg.seed
        if cfg.dola_layer is not None:
            values['dola_layer'] = cfg.dola_layer
        try:
            return self.native.validate_sampling(values)
        except ValueError as exc:
            raise APIError(400, str(exc)) from exc

    def validate_sampling(self, cfg):
        self._sampling(cfg)

    def generate_stream(self, prompt_bytes, max_bytes, sampling_cfg):
        # The HTTP layer owns stop detection and UTF-8 assembly; do not double-filter.
        yield from self.native.generate_stream(prompt_bytes, max_bytes, self._sampling(sampling_cfg))

    @contextmanager
    def apply_surgery(self, edits):
        try:
            with self.native.stage_surgery(edits) as (receipt, commit):
                yield SurgeryCandidate(receipt['fw128_baseline_bpb'], receipt['fw128_bpb'],
                                       commit or (lambda: None), receipt.get('reason') if commit is None else None)
        except PermissionError as exc:
            raise APIError(403, str(exc)) from exc
        except ValueError as exc:
            raise APIError(400, str(exc)) from exc


def _trusted_callable(path, digest, name):
    """Only explicit operator-owned, digest-pinned Python code; never HTTP data."""
    if not path or not digest:
        raise ValueError(f'{name} requires a trusted file and independent SHA-256')
    raw = Path(path).read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest.lower():
        raise ValueError(f'{name} SHA-256 mismatch')
    namespace = {'__name__': f'_phase162_{name}', '__file__': str(Path(path).resolve())}
    exec(compile(raw, str(path), 'exec'), namespace)
    result = namespace.get(name)
    if not callable(result):
        raise ValueError(f'Trusted file must define {name}')
    return result


def create_native_backend(args):
    # Append only the exact sibling directory; never add the prototype repo root
    # ahead of the pinned native checkout on PYTHONPATH.
    sibling = Path(__file__).resolve().parent.parent / 'phase162b_native_backend_adapter'
    sys.path.insert(0, str(sibling))
    from native_nexus_backend import NativeNexusBackend
    formatter = _trusted_callable(args.prompt_formatter, args.prompt_formatter_sha256, 'format_prompt')
    policy = None
    if args.enable_surgery_endpoint:
        policy = _trusted_callable(args.surgery_policy, args.surgery_policy_sha256, 'build_policy')()
    elif args.surgery_policy or args.surgery_policy_sha256:
        raise ValueError('Surgery policy supplied while surgery disabled')
    return NativeHTTPBackend(NativeNexusBackend(args.checkpoint, args.snapshot_sha256,
        prompt_formatter=formatter, device=args.device, default_dola_layer=args.dola_layer,
        enable_surgery_endpoint=args.enable_surgery_endpoint, surgery_policy=policy,
        audit_weights=args.audit_weights))


class NexusSnapshotLoader:
    """Explicit trusted adapter factory hook; no speculative checkpoint parsing."""
    @staticmethod
    def load(path, expected_sha, factory_spec):
        path = Path(path).resolve(strict=True)
        if not isinstance(expected_sha, str) or len(expected_sha) != 64 or any(c not in '0123456789abcdef' for c in expected_sha):
            raise ValueError('Expected lowercase SHA-256 required')
        def digest():
            h = hashlib.sha256()
            with path.open('rb') as f:
                for block in iter(lambda: f.read(1 << 20), b''):
                    h.update(block)
            return h.hexdigest()
        if digest() != expected_sha:
            raise ValueError('Snapshot SHA-256 mismatch')
        module, sep, name = factory_spec.partition(':')
        if not sep or not module or not name:
            raise ValueError('Adapter must be module:factory')
        backend = getattr(importlib.import_module(module), name)(path, expected_sha)
        if not isinstance(backend, NexusBackend):
            raise TypeError('Adapter must return NexusBackend')
        info = backend.model_info()
        if info.mock or info.snapshot_sha != expected_sha or digest() != expected_sha:
            raise ValueError('Backend snapshot identity mismatch')
        return backend


def integer(value, name, lo, hi):
    if type(value) is not int or not lo <= value <= hi:
        raise APIError(400, f'{name} must be an integer in [{lo}, {hi}]')
    return value


def boolean(value, name):
    if type(value) is not bool:
        raise APIError(400, f'{name} must be boolean')
    return value


def string(value, name):
    if not isinstance(value, str):
        raise APIError(400, f'{name} must be text')
    try:
        value.encode('utf-8')
    except UnicodeEncodeError:
        raise APIError(400, f'{name} contains invalid Unicode') from None
    return value


def parse_chat(body, info):
    allowed = {'model', 'messages', 'stream', 'max_tokens', 'max_bytes',
               'max_completion_tokens', 'temperature', 'stop', 'seed', 'dola_layer',
               'adaptive_minp', 'radix_cache', 'grammar_mode', 'stream_options', 'n'}
    if body.keys() - allowed:
        raise APIError(400, 'Unsupported chat fields: ' + ', '.join(sorted(body.keys() - allowed)))
    if body.get('model', info.model) != info.model:
        raise APIError(404, 'Unknown model')
    if 'n' in body:
        integer(body['n'], 'n', 1, 1)
    messages = body.get('messages')
    if not isinstance(messages, list) or not messages:
        raise APIError(400, 'messages must be a nonempty list')
    for m in messages:
        if not isinstance(m, dict) or set(m) != {'role', 'content'} or m['role'] not in ('system', 'developer', 'user', 'assistant'):
            raise APIError(400, 'Only text messages with supported roles are accepted')
        string(m['content'], 'message content')
    limits = [integer(body[k], k, 1, MAX_OUTPUT) for k in ('max_bytes', 'max_tokens', 'max_completion_tokens') if k in body]
    if len(set(limits)) > 1:
        raise APIError(400, 'Byte limit aliases disagree')
    limit = limits[0] if limits else 256
    stream = boolean(body.get('stream', False), 'stream')
    options = body.get('stream_options', {})
    if not isinstance(options, dict) or options.keys() - {'include_usage'}:
        raise APIError(400, 'Unsupported stream_options')
    usage = boolean(options.get('include_usage', False), 'include_usage')
    if options and not stream:
        raise APIError(400, 'stream_options requires stream=true')
    temp = body.get('temperature', 1.0)
    if type(temp) not in (int, float) or not 0 <= temp <= 2:
        raise APIError(400, 'temperature must be finite and in [0, 2]')
    stops = body.get('stop', [])
    if isinstance(stops, str):
        stops = [stops]
    if stops is None:
        stops = []
    if not isinstance(stops, list) or len(stops) > MAX_STOPS:
        raise APIError(400, 'Invalid stop list')
    for stop in stops:
        if not string(stop, 'stop') or len(stop) > 1024:
            raise APIError(400, 'Stop must contain 1–1024 characters')
    cfg = SamplingConfig(float(temp),
        None if body.get('seed') is None else integer(body['seed'], 'seed', 0, 2**63-1),
        None if body.get('dola_layer') is None else integer(body['dola_layer'], 'dola_layer', -1, 65535),
        boolean(body.get('adaptive_minp', False), 'adaptive_minp'),
        boolean(body.get('radix_cache', False), 'radix_cache'),
        None if body.get('grammar_mode') is None else string(body['grammar_mode'], 'grammar_mode'))
    return messages, limit, stream, usage, stops, cfg


class ByteCompletion:
    """One bounded generation; no partial UTF-8 or stop prefix reaches clients."""
    def __init__(self, backend, prompt, limit, cfg, stops):
        self.backend, self.prompt, self.limit, self.cfg, self.stops = backend, prompt, limit, cfg, stops
        self.count = 0
        self.reason = 'stop'

    def pieces(self):
        decoder = codecs.getincrementaldecoder('utf-8')(errors='replace')
        pending = ''
        source = iter(self.backend.generate_stream(self.prompt, self.limit, self.cfg))
        try:
            for raw in source:
                if type(raw) is int and 0 <= raw <= 255:
                    raw = bytes((raw,))
                if not isinstance(raw, bytes) or not raw:
                    raise ValueError('Backend must yield nonempty bytes or byte IDs')
                # Decode byte-by-byte to count exactly through the first stop,
                # even when the adapter supplies a large chunk.
                for b in raw:
                    self.count += 1
                    pending += decoder.decode(bytes((b,)), final=False)
                    matches = [pending.find(s) for s in self.stops if s in pending]
                    if matches:
                        prefix = pending[:min(matches)]
                        if prefix:
                            yield prefix
                        return
                    # Only retain the longest suffix that could start a stop.
                    keep = 0
                    for s in self.stops:
                        for n in range(min(len(s)-1, len(pending)), keep, -1):
                            if pending.endswith(s[:n]):
                                keep = n
                                break
                    ready = pending[:-keep] if keep else pending
                    pending = pending[-keep:] if keep else ''
                    if ready:
                        yield ready
                    if self.count == self.limit:
                        self.reason = 'length'
                        if pending:
                            yield pending
                        return
            if pending:
                yield pending
            # Deliberately discard incomplete terminal UTF-8 bytes; invalid
            # interior sequences are replaced with U+FFFD by the decoder.
        finally:
            close = getattr(source, 'close', None)
            if close:
                close()

    def usage(self):
        return {'prompt_tokens': len(self.prompt), 'completion_tokens': self.count,
                'total_tokens': len(self.prompt) + self.count}


class NexusHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, address, backend, *, allow_non_local=False, enable_surgery_endpoint=False):
        host, port = address
        # Require literal IPv4, so hostname resolution cannot widen the bind.
        ip = ipaddress.IPv4Address(host)
        if str(ip) != '127.0.0.1' or allow_non_local:
            raise ValueError('Only localhost 127.0.0.1 is allowed; --allow-non-local is disabled')
        self.backend = backend
        self.enable_surgery_endpoint = enable_surgery_endpoint
        self.backend_lock = threading.Lock()
        self.last_bytes_per_sec = None
        self.slots = threading.BoundedSemaphore(16)
        super().__init__((str(ip), port), Handler)

    def get_request(self):
        sock, addr = super().get_request()
        sock.settimeout(10)
        return sock, addr

    def process_request(self, request, client_address):
        if not self.slots.acquire(blocking=False):
            self.shutdown_request(request)
            return
        try:
            super().process_request(request, client_address)
        except BaseException:
            self.slots.release()
            raise

    def process_request_thread(self, request, client_address):
        try:
            super().process_request_thread(request, client_address)
        finally:
            self.slots.release()


def encode_json(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(',', ':')).encode('utf-8')


def reject_constant(value):
    raise ValueError('Nonfinite JSON number')


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError('Duplicate JSON key')
        result[key] = value
    return result


class Handler(BaseHTTPRequestHandler):
    protocol_version = 'HTTP/1.0'  # close-delimited SSE; no chunked input/keepalive
    server_version = 'NexusLocal/162'
    sys_version = ''

    def log_message(self, *args):
        pass  # Never log prompts, headers or fact edits.

    def json_response(self, status, body):
        raw = encode_json(body)
        self.send_response(status)
        self.send_header('Content-Type', 'application/json; charset=utf-8')
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('Connection', 'close')
        self.end_headers()
        self.wfile.write(raw)

    def error(self, status, message):
        self.json_response(status, {'error': {'message': message, 'type': 'invalid_request_error' if status < 500 else 'server_error', 'code': str(status)}})

    def check_local(self):
        host, port = self.server.server_address
        names = {f'127.0.0.1:{port}', f'localhost:{port}', f'{host}:{port}'}
        # Explicit non-local binding allows numeric destination addresses only.
        hosts = self.headers.get_all('Host', [])
        if len(hosts) != 1:
            raise APIError(400, 'Exactly one Host header required')
        authority = hosts[0].lower()
        if authority not in names:
            try:
                h, p = authority.rsplit(':', 1)
                valid = host == '0.0.0.0' and str(ipaddress.IPv4Address(h)) == h and p == str(port)
            except ValueError:
                valid = False
            if not valid:
                raise APIError(403, 'Untrusted Host')
        if self.headers.get_all('Origin') or self.headers.get('Sec-Fetch-Site') in ('cross-site', 'same-site'):
            raise APIError(403, 'Browser-origin requests are not supported')

    def read_body(self):
        if self.headers.get_all('Transfer-Encoding'):
            raise APIError(400, 'Transfer-Encoding is unsupported')
        sizes = self.headers.get_all('Content-Length', [])
        if len(sizes) != 1 or not sizes[0].isascii() or not sizes[0].isdigit():
            raise APIError(400, 'Valid Content-Length required')
        digits = sizes[0].lstrip('0') or '0'
        if len(digits) > 7 or int(digits) > MAX_BODY:
            raise APIError(413, 'Request exceeds 1 MiB')
        size = int(digits)
        if self.headers.get_content_type() != 'application/json':
            raise APIError(400, 'Content-Type must be application/json')
        try:
            raw = self.rfile.read(size)
            if len(raw) != size:
                raise ValueError('Incomplete body')
            body = json.loads(raw.decode('utf-8'), parse_constant=reject_constant, object_pairs_hook=unique_object)
        except (ValueError, RecursionError, TimeoutError):
            raise APIError(400, 'Malformed JSON or incomplete body') from None
        if not isinstance(body, dict):
            raise APIError(400, 'JSON object required')
        return body

    def do_GET(self):
        self.dispatch('GET')

    def do_POST(self):
        self.dispatch('POST')

    def dispatch(self, method):
        self.close_connection = True
        try:
            self.check_local()
            if method == 'GET' and self.path in ('/health', '/v1/models'):
                with self.server.backend_lock:
                    info = self.server.backend.model_info()
                    rate = info.bytes_per_sec if info.bytes_per_sec is not None else self.server.last_bytes_per_sec
                if self.path == '/health':
                    details = {} if info.storage_dtype is None else {'storage_dtype': info.storage_dtype, 'compute_dtype': info.compute_dtype, 'device': info.device, 'donor_forward_calls': info.donor_forward_calls, 'snapshot_sha256': info.snapshot_sha}
                    self.json_response(200, {'status': 'ok', 'model': info.model, 'snapshot_sha': info.snapshot_sha, 'bytes_per_sec': rate, 'mock': info.mock, **details})
                else:
                    self.json_response(200, {'object': 'list', 'data': [{'id': info.model, 'object': 'model', 'created': 0, 'owned_by': 'local'}]})
            elif method == 'POST' and self.path == '/v1/chat/completions':
                body = self.read_body()
                with self.server.backend_lock:
                    self.chat(body)
            elif method == 'POST' and self.path == '/v1/surgery':
                if not self.server.enable_surgery_endpoint:
                    raise APIError(403, 'Surgery disabled')
                body = self.read_body()
                with self.server.backend_lock:
                    self.surgery(body)
            else:
                raise APIError(404, 'Endpoint not found')
        except APIError as exc:
            self.error(exc.status, str(exc))
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            pass
        except Exception:
            self.error(500, 'Backend or server failure')

    def chat(self, body):
        backend = self.server.backend
        info = backend.model_info()
        messages, limit, stream, include_usage, stops, cfg = parse_chat(body, info)
        backend.validate_sampling(cfg)
        if isinstance(backend, NativeHTTPBackend) and limit > 4096:
            raise APIError(400, 'Native byte limit is 4096')
        prompt = backend.format_prompt(messages)
        if not isinstance(prompt, bytes) or len(prompt) > MAX_BODY:
            raise APIError(400, 'Formatted prompt exceeds 1 MiB or is not bytes')
        completion = ByteCompletion(backend, prompt, limit, cfg, stops)
        started = time.perf_counter()
        def record_rate():
            self.server.last_bytes_per_sec = completion.count / max(time.perf_counter() - started, 1e-9)
        common = {'id': 'chatcmpl-' + uuid.uuid4().hex, 'created': int(time.time()), 'model': info.model}
        if not stream:
            with closing(completion.pieces()) as pieces:
                text = ''.join(pieces)
            record_rate()
            self.json_response(200, {**common, 'object': 'chat.completion', 'choices': [{'index': 0, 'message': {'role': 'assistant', 'content': text}, 'finish_reason': completion.reason}], 'usage': completion.usage()})
            return
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
        self.send_header('Cache-Control', 'no-cache, no-store')
        self.send_header('Connection', 'close')
        self.end_headers()
        def event(obj):
            self.wfile.write(b'data: ' + (b'[DONE]' if obj is None else encode_json(obj)) + b'\n\n')
            self.wfile.flush()
        def chunk(delta, reason=None):
            event({**common, 'object': 'chat.completion.chunk', 'choices': [{'index': 0, 'delta': delta, 'finish_reason': reason}], **({'usage': None} if include_usage else {})})
        try:
            chunk({'role': 'assistant'})
            with closing(completion.pieces()) as pieces:
                for piece in pieces:
                    chunk({'content': piece})
            record_rate()
            chunk({}, completion.reason)
            if include_usage:
                event({**common, 'object': 'chat.completion.chunk', 'choices': [], 'usage': completion.usage()})
            event(None)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            return
        except Exception:
            # HTTP status already committed; emit SSE error, not a second HTTP response.
            try:
                event({'error': {'message': 'Backend generation failed', 'type': 'server_error'}})
                event(None)
            except OSError:
                pass

    def surgery(self, body):
        edits = body.get('edits')
        if set(body) != {'edits'} or not isinstance(edits, list) or not 1 <= len(edits) <= 64:
            raise APIError(400, 'Provide 1–64 fact edits')
        for edit in edits:
            keys = ('prompt', 'target') if isinstance(self.server.backend, NativeHTTPBackend) else ('subject', 'fact')
            if not isinstance(edit, dict) or set(edit) != set(keys):
                raise APIError(400, 'Each edit requires ' + ' and '.join(keys))
            for k in keys:
                if not string(edit[k], k).strip():
                    raise APIError(400, 'Empty fact edit')
        backend = self.server.backend
        info = backend.model_info()
        with backend.apply_surgery(edits) as tx:
            if not isinstance(tx, SurgeryCandidate) or not callable(tx.commit):
                raise APIError(500, 'Invalid surgery transaction')
            a, b = tx.baseline_bpb, tx.candidate_bpb
            if any(type(v) not in (int, float) or not 0 <= v <= 1e6 or not math.isfinite(v) for v in (a, b)):
                raise APIError(409, 'Invalid fw128 evidence; surgery rejected')
            delta = Decimal(str(b)) - Decimal(str(a))
            if tx.rejection or delta > Decimal('0.01'):
                raise APIError(409, 'fw128 guard exceeded; surgery rejected')
            tx.commit()
        self.json_response(200, {'status': 'applied', 'mock': info.mock, 'edit_count': len(edits), 'fw128_baseline_bpb': a, 'fw128_candidate_bpb': b, 'fw128_delta_bpb': float(delta), 'snapshot_sha_before': info.snapshot_sha})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--allow-non-local', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--enable-surgery-endpoint', action='store_true')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--mock', action='store_true')
    mode.add_argument('--snapshot')
    mode.add_argument('--backend', choices=('mock', 'native'))
    parser.add_argument('--checkpoint')
    parser.add_argument('--device', choices=('auto', 'cpu', 'cuda'), default='auto')
    parser.add_argument('--dola-layer', type=int, choices=(-1, 10), default=10)
    parser.add_argument('--cache-dola', action='store_true', help='Cached DoLa is always enabled for native')
    parser.add_argument('--audit-weights', action='store_true')
    parser.add_argument('--prompt-formatter')
    parser.add_argument('--prompt-formatter-sha256')
    parser.add_argument('--surgery-policy')
    parser.add_argument('--surgery-policy-sha256')
    parser.add_argument('--snapshot-sha256')
    parser.add_argument('--adapter')
    args = parser.parse_args(argv)
    try:
        if args.host != '127.0.0.1' or args.allow_non_local:
            raise ValueError('Only localhost 127.0.0.1 is allowed')
        if args.backend == 'native':
            if not args.checkpoint or not args.snapshot_sha256 or args.adapter:
                raise ValueError('Native backend requires --checkpoint and --snapshot-sha256')
            backend = create_native_backend(args)
        elif args.snapshot:
            if args.enable_surgery_endpoint:
                raise ValueError('CLI surgery requires native backend and verified policy')
            if not args.adapter or not args.snapshot_sha256:
                raise ValueError('Snapshot requires --adapter and --snapshot-sha256')
            backend = NexusSnapshotLoader.load(args.snapshot, args.snapshot_sha256, args.adapter)
        else:
            if any((args.adapter, args.snapshot_sha256, args.checkpoint, args.prompt_formatter, args.prompt_formatter_sha256, args.surgery_policy, args.surgery_policy_sha256, args.audit_weights)):
                raise ValueError('Native options cannot be used with mock')
            if args.enable_surgery_endpoint:
                raise ValueError('CLI surgery requires native backend and verified policy')
            backend = MockRawByteBackend()
        server = NexusHTTPServer((args.host, args.port), backend, allow_non_local=args.allow_non_local, enable_surgery_endpoint=args.enable_surgery_endpoint)
    except (ValueError, OSError, ImportError, TypeError, RuntimeError) as exc:
        parser.error(str(exc))
    with server:
        print(f'Nexus {backend.model_info().model} listening on http://{server.server_address[0]}:{server.server_port}/v1', flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == '__main__':
    # Keep the contract class identity stable for adapter imports when launched as a script.
    import sys
    sys.modules.setdefault('nexus_local_server', sys.modules[__name__])
    main()
