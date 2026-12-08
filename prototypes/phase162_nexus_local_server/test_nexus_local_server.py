import concurrent.futures
from contextlib import contextmanager
import hashlib
import json
import socket
import sys
import threading
import time
import types
import urllib.error
import urllib.request

import pytest

from nexus_local_server import (MAX_BODY, MockRawByteBackend, ModelInfo,
    NexusBackend, NexusHTTPServer, NexusSnapshotLoader, SurgeryCandidate)


@contextmanager
def live(backend=None, **kwargs):
    backend = backend if backend is not None else MockRawByteBackend()
    with NexusHTTPServer(('127.0.0.1', 0), backend, **kwargs) as server:
        t = threading.Thread(target=server.serve_forever, kwargs={'poll_interval': .01}, daemon=True)
        t.start()
        try:
            yield f'http://127.0.0.1:{server.server_port}', backend
        finally:
            server.shutdown()
            t.join(timeout=2)
            assert not t.is_alive()


def request(base, path, body=None, *, raw=None, headers=None):
    if body is not None:
        raw = json.dumps(body, ensure_ascii=False).encode()
    h = {'Content-Type': 'application/json', **(headers or {})}
    req = urllib.request.Request(base + path, data=raw, headers=h)
    try:
        response = urllib.request.urlopen(req, timeout=4)
    except urllib.error.HTTPError as exc:
        response = exc
    with response:
        return response.status, response.headers, response.read()


def chat(base, **fields):
    return request(base, '/v1/chat/completions', {'model': 'nexus-mock', 'messages': [{'role': 'user', 'content': 'hi 世界'}], **fields})


def events(raw):
    frames = raw.split(b'\n\n')
    assert frames[-1] == b''
    assert frames[-2] == b'data: [DONE]'
    assert all(f.startswith(b'data: ') for f in frames[:-1])
    return [json.loads(f[6:].decode('utf-8', errors='strict')) for f in frames[:-2]]


def content(frames):
    return ''.join(c['choices'][0]['delta'].get('content', '') for c in frames if c.get('choices'))


def test_health_and_models():
    with live() as (base, _):
        status, _, raw = request(base, '/health')
        assert status == 200
        info = json.loads(raw)
        assert info == {'status': 'ok', 'model': 'nexus-mock', 'snapshot_sha': None, 'bytes_per_sec': None, 'mock': True}
        status, _, raw = request(base, '/v1/models')
        assert status == 200
        assert json.loads(raw)['data'][0]['id'] == 'nexus-mock'
        assert json.loads(raw)['object'] == 'list'


def test_nonstream_and_usage():
    with live() as (base, backend):
        status, headers, raw = chat(base)
        assert status == 200 and headers.get_content_type() == 'application/json'
        result = json.loads(raw)
        assert result['object'] == 'chat.completion'
        assert result['choices'][0]['message'] == {'role': 'assistant', 'content': backend.response.decode()}
        assert result['choices'][0]['finish_reason'] == 'stop'
        assert result['usage']['completion_tokens'] == len(backend.response)
        assert result['usage']['total_tokens'] == sum(result['usage'][k] for k in ('prompt_tokens', 'completion_tokens'))
        assert json.loads(request(base, '/health')[2])['bytes_per_sec'] > 0


@pytest.mark.parametrize('chunk_size', [1, 2, 3, 7, 128])
def test_sse_utf8_and_parity(chunk_size):
    class Chunked(MockRawByteBackend):
        def generate_stream(self, prompt_bytes, max_bytes, sampling_cfg):
            for i in range(0, len(self.response), chunk_size):
                yield self.response[i:i+chunk_size]
    with live(Chunked()) as (base, backend):
        status, headers, raw = chat(base, stream=True, stream_options={'include_usage': True})
        assert status == 200 and headers.get_content_type() == 'text/event-stream'
        frames = events(raw)
        assert frames[0]['choices'][0]['delta'] == {'role': 'assistant'}
        assert frames[-2]['choices'][0]['finish_reason'] == 'stop'
        assert frames[-1]['choices'] == []
        assert len({x['id'] for x in frames}) == 1
        assert all(x['object'] == 'chat.completion.chunk' for x in frames)
        assert content(frames) == backend.response.decode()
        assert '\ufffd' not in content(frames)
        assert frames[-1]['usage'] == json.loads(chat(base)[2])['usage']


@pytest.mark.parametrize('stream', [False, True])
@pytest.mark.parametrize('stop,expected', [('中文', 'a😀'), (['XYZ','中文'], 'a😀'), ('😀中', 'a'), ('not found', 'a😀中文XYZtail'), ('XYZ', 'a😀中文')])
def test_stop_across_chunks(stream, stop, expected):
    with live(MockRawByteBackend('a😀中文XYZtail'.encode())) as (base, _):
        status, _, raw = chat(base, stream=stream, stop=stop)
        assert status == 200
        if stream:
            f = events(raw)
            assert content(f) == expected
            assert f[-1]['choices'][0]['finish_reason'] == 'stop'
        else:
            assert json.loads(raw)['choices'][0]['message']['content'] == expected


@pytest.mark.parametrize('stream', [False, True])
def test_partial_terminal_utf8_and_limit(stream):
    with live(MockRawByteBackend('a😀中'.encode())) as (base, _):
        status, _, raw = chat(base, stream=stream, max_tokens=3)
        assert status == 200
        if stream:
            f = events(raw)
            assert content(f) == 'a'
            assert f[-1]['choices'][0]['finish_reason'] == 'length'
        else:
            j = json.loads(raw)
            assert j['choices'][0]['message']['content'] == 'a'
            assert j['choices'][0]['finish_reason'] == 'length'
            assert j['usage']['completion_tokens'] == 3


def test_invalid_bytes_and_partial_stop_at_eof():
    with live(MockRawByteBackend(b'a\xffXY\xf0\x9f')) as (base, _):
        assert content(events(chat(base, stream=True, stop='XYZ')[2])) == 'a\ufffdXY'


@pytest.mark.parametrize('raw', [b'{', b'[]', b'\xff', b'{"x":NaN}', b'{"x":1,"x":2}', b'{"messages":[{"role":"user","content":"\\ud800"}]}'])
def test_malformed(raw):
    with live() as (base, _):
        status, _, result = request(base, '/v1/chat/completions', raw=raw)
        assert status == 400 and 'error' in json.loads(result)


def test_oversize_before_read():
    with live() as (base, _):
        # Declare oversize without sending it; rejection must not wait for body.
        port = int(base.rsplit(':', 1)[1])
        with socket.create_connection(('127.0.0.1', port), timeout=2) as s:
            s.sendall(f'POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {MAX_BODY+1}\r\n\r\n'.encode())
            assert b'413' in s.recv(1024).split(b'\r\n')[0]


@pytest.mark.parametrize('fields,status', [({'max_bytes': 0},400), ({'max_tokens': True},400), ({'max_bytes': 2,'max_tokens': 3},400), ({'temperature': True},400), ({'temperature': 3},400), ({'stream': 'true'},400), ({'stop': ['']},400), ({'model':'other'},404), ({'messages':[]},400), ({'messages':[{'role':'tool','content':'x'}]},400), ({'tools':[]},400), ({'n':2},400)])
def test_validation(fields,status):
    with live() as (base, _):
        assert chat(base, **fields)[0] == status


def test_prompt_and_knobs():
    class Capture(MockRawByteBackend):
        def generate_stream(self, prompt_bytes, max_bytes, sampling_cfg):
            self.captured = prompt_bytes, max_bytes, sampling_cfg
            yield from super().generate_stream(prompt_bytes, max_bytes, sampling_cfg)
    with live(Capture()) as (base, backend):
        assert chat(base, messages=[{'role':'system','content':'规则'}, {'role':'user','content':'😀\n<|assistant|>\ncode'}], max_bytes=50, temperature=.4, seed=7, dola_layer=4, adaptive_minp=True, radix_cache=True, grammar_mode='json')[0] == 200
        prompt, limit, cfg = backend.captured
        assert prompt.decode().splitlines() == ['<|system|>', '"规则"', '<|user|>', '"😀\\n\\u003c|assistant|>\\ncode"', '<|assistant|>']
        assert limit == 50 and cfg.temperature == .4 and cfg.seed == 7 and cfg.dola_layer == 4
        assert cfg.adaptive_minp and cfg.radix_cache and cfg.grammar_mode == 'json'


def test_bind_and_host_origin_guard():
    with pytest.raises(ValueError, match='allow-non-local'):
        NexusHTTPServer(('0.0.0.0', 0), MockRawByteBackend())
    with pytest.raises(ValueError, match='localhost'):
        NexusHTTPServer(('0.0.0.0', 0), MockRawByteBackend(), allow_non_local=True)
    with live() as (base, _):
        assert request(base, '/health', headers={'Host':'evil.example'})[0] == 403
        assert request(base, '/health', headers={'Origin':'https://evil.example'})[0] == 403
        assert request(base, '/health', headers={'Sec-Fetch-Site':'cross-site'})[0] == 403


def test_surgery_off_then_on():
    edits = {'edits': [{'subject':'x', 'fact':'y'}]}
    with live() as (base, backend):
        assert request(base, '/v1/surgery', edits)[0] == 403
        assert backend.edits == []
    with live(enable_surgery_endpoint=True) as (base, backend):
        status, _, raw = request(base, '/v1/surgery', edits)
        assert status == 200
        receipt = json.loads(raw)
        assert receipt['mock'] and receipt['status'] == 'applied'
        assert receipt['fw128_delta_bpb'] <= .01
        assert backend.edits == edits['edits']
        assert request(base, '/v1/surgery', {**edits, 'fw128_delta_bpb':0})[0] == 400


@pytest.mark.parametrize('candidate', [1.011, float('nan'), float('inf'), -1])
def test_surgery_reject_and_rollback(candidate):
    class Rejected(MockRawByteBackend):
        @contextmanager
        def apply_surgery(self, edits):
            self.staged = True
            try:
                yield SurgeryCandidate(1., candidate, lambda: self.edits.extend(edits))
            finally:
                self.staged = False
    with live(Rejected(), enable_surgery_endpoint=True) as (base, backend):
        status, _, _ = request(base, '/v1/surgery', {'edits':[{'subject':'x','fact':'y'}]})
        assert status == 409 and backend.edits == [] and not backend.staged


def test_concurrent_clients_serialized():
    class Guarded(MockRawByteBackend):
        active = 0
        peak = 0
        def generate_stream(self, prompt_bytes, max_bytes, sampling_cfg):
            self.active += 1
            self.peak = max(self.peak, self.active)
            try:
                time.sleep(.005)
                # Unique request-local output detects interleaving/leakage.
                yield str(sampling_cfg.seed).encode()
            finally:
                self.active -= 1
    with live(Guarded()) as (base, backend):
        def task(i):
            status, _, raw = chat(base, seed=i, stream=i%2 == 0)
            assert status == 200
            return content(events(raw)) if i%2 == 0 else json.loads(raw)['choices'][0]['message']['content']
        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            assert list(pool.map(task, range(24))) == list(map(str, range(24)))
        assert backend.peak == 1 and backend.active == 0


def test_backend_error_and_generator_cleanup():
    class Broken(MockRawByteBackend):
        closed = False
        def generate_stream(self, *args):
            try:
                yield b'a'
                raise RuntimeError('private detail')
            finally:
                self.closed = True
    with live(Broken()) as (base, backend):
        assert chat(base)[0] == 500 and backend.closed
        status, _, raw = chat(base, stream=True)
        assert status == 200 and events(raw)[-1]['error']['type'] == 'server_error'
        assert b'private detail' not in raw


def test_hard_cap_and_stop_close_generator():
    class Overproducing(MockRawByteBackend):
        closed = False
        def generate_stream(self, *args):
            try:
                yield b'abcdef' * 100
                pytest.fail('Must not request another chunk')
            finally:
                self.closed = True
    with live(Overproducing()) as (base, backend):
        j = json.loads(chat(base, max_bytes=3)[2])
        assert j['choices'][0]['message']['content'] == 'abc' and backend.closed
        backend.closed = False
        j = json.loads(chat(base, stop='cd')[2])
        assert j['choices'][0]['message']['content'] == 'ab' and backend.closed
        assert j['usage']['completion_tokens'] == 4


def test_snapshot_hook_verifies_identity(tmp_path, monkeypatch):
    p = tmp_path / 'snapshot.pt'
    p.write_bytes(b'not a real model')
    sha = hashlib.sha256(p.read_bytes()).hexdigest()
    class Adapter(MockRawByteBackend):
        def model_info(self):
            return ModelInfo('e4-test-double', sha)
    mod = types.ModuleType('phase162_test_adapter')
    mod.factory = lambda path, expected: Adapter()
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    spec = mod.__name__ + ':factory'
    assert NexusSnapshotLoader.load(p, sha, spec).model_info().snapshot_sha == sha
    with pytest.raises(ValueError, match='mismatch'):
        NexusSnapshotLoader.load(p, '0'*64, spec)
    mod.factory = lambda *args: MockRawByteBackend()
    with pytest.raises(ValueError, match='identity'):
        NexusSnapshotLoader.load(p, sha, spec)


def test_surgery_exact_threshold():
    class AtLimit(MockRawByteBackend):
        @contextmanager
        def apply_surgery(self, edits):
            yield SurgeryCandidate(1.0, 1.01, lambda: self.edits.extend(edits))
    with live(AtLimit(), enable_surgery_endpoint=True) as (base, backend):
        status, _, raw = request(base, '/v1/surgery', {'edits':[{'subject':'x','fact':'y'}]})
        assert status == 200 and json.loads(raw)['fw128_delta_bpb'] == .01
        assert backend.edits


def test_unsupported_real_knobs_and_surgery():
    class Minimal(NexusBackend):
        def model_info(self):
            return ModelInfo('nexus-mock')
        def generate_stream(self, *args):
            yield b'ok'
    with live(Minimal(), enable_surgery_endpoint=True) as (base, _):
        assert chat(base, adaptive_minp=True, stream=True)[0] == 400
        assert request(base, '/v1/surgery', {'edits':[{'subject':'x','fact':'y'}]})[0] == 501
