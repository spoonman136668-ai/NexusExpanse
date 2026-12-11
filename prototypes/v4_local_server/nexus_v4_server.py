"""Unified NexusExpanse v4.1 / v4.0 Local Server + Zero-Dependency Built-In Browser UI.

Supports BOTH v4.1 322.80M Top-2 ResMoE (default: v41_324m_resmoe_sft_p164v2_int8.pt) and
v4.0 124.54M Dense Fast Mode (2abd2914ac27), plus the Phase 326Q runtime context stack
(326D packed-separator bitmask + 326G soft consensus attenuation + 326Q 8-byte LUT) enabled by default.

Endpoints:
  GET  /                         -> Built-in zero-dependency Browser UI (vanilla HTML/CSS/JS)
  GET  /v1/models                -> OpenAI-compatible model list (v4.1 ResMoE + v4.0 Dense presets)
  POST /v1/chat/completions      -> OpenAI-compatible chat completions (UTF-8-safe incremental SSE & JSON, use_326q toggle)
  POST /v1/nexus/model           -> Live switch between v4.1 ResMoE and v4.0 Dense checkpoints (or custom path)
  POST /v1/nexus/session/save    -> Persist exact 2.625 MiB O(1) state + Span-Paged-ReMem snapshot
  POST /v1/nexus/session/load    -> Resume exact O(1) state + Span-Paged-ReMem snapshot (0.0 diff)
  POST /v1/nexus/session/reset   -> Reset recurrent state (optional clear_index)
  POST /v1/nexus/index           -> Read-only local file/repo pre-indexing into Span-Paged-ReMem
  POST /v1/nexus/cartridge       -> Hot-swap mount / unmount cartridge (0.0 unmount drift)
  GET  /v1/nexus/status          -> Live model SHA, arch, 326Q state, VRAM MiB, O(1) state MiB, session, cartridge, B/s
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import signal
import threading
import time
import uuid

from v4_runtime import UTF8StreamChunker, V4BitExactFastSession

DEFAULT_V41_SFT_SNAP = Path("/mnt/c/Users/camar/nexus_out/v41_324m_resmoe_sft_p164v2_int8.pt")
DEFAULT_V41_BASE_SNAP = Path("/mnt/c/Users/camar/nexus_out/v41_324m_resmoe_base_overnight_int8.pt")
DEFAULT_V40_SFT_SNAP = Path("/mnt/c/Users/camar/nexus_out/v4_125m_1013mb_sft_p164v2_int8.pt")
DEFAULT_V40_BASE_SNAP = Path("/mnt/c/Users/camar/nexus_out/v4_125m_base_1250mb_int8.pt")
DEFAULT_SESSION_DIR = Path("/mnt/c/Users/camar/nexus_out/v4_sessions")

MODEL_PRESETS = {
    "nexus-v4.1-324m-resmoe": DEFAULT_V41_SFT_SNAP,
    "nexus-v4.1-324m-base": DEFAULT_V41_BASE_SNAP,
    "nexus-v4-125m": DEFAULT_V40_SFT_SNAP,
    "nexus-v4-125m-base": DEFAULT_V40_BASE_SNAP,
}

BROWSER_UI_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>NexusExpanse v4.1 Local Console</title>
<style>
  :root {
    --bg:#0b0f17; --panel:#121826; --panel2:#182032; --border:#25314a;
    --text:#e6edf7; --muted:#8ea0bd; --accent:#4fd1c5; --accent2:#7c9cff; --ok:#38d39f; --warn:#f6ad55;
  }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif; background:var(--bg); color:var(--text); height:100vh; display:flex; flex-direction:column; }
  header { display:flex; align-items:center; justify-content:space-between; padding:12px 18px; background:var(--panel); border-bottom:1px solid var(--border); gap:12px; flex-wrap:wrap; }
  .brand { font-weight:700; font-size:16px; letter-spacing:0.3px; display:flex; align-items:center; gap:8px; }
  .dot { width:9px; height:9px; border-radius:50%; background:var(--ok); box-shadow:0 0 8px var(--ok); }
  .pills { display:flex; flex-wrap:wrap; gap:8px; font-size:12px; }
  .pill { background:var(--panel2); border:1px solid var(--border); padding:4px 10px; border-radius:999px; color:var(--muted); }
  .pill b { color:var(--text); font-weight:600; }
  main { display:grid; grid-template-columns:1fr 340px; flex:1; min-height:0; }
  @media (max-width:900px) { main { grid-template-columns:1fr; } aside { border-left:none; border-top:1px solid var(--border); } }
  .chat-col { display:flex; flex-direction:column; min-height:0; }
  #messages { flex:1; overflow-y:auto; padding:18px; display:flex; flex-direction:column; gap:12px; }
  .msg { max-width:85%; padding:12px 14px; border-radius:12px; line-height:1.5; white-space:pre-wrap; word-break:break-word; font-size:14px; }
  .msg.user { align-self:flex-end; background:#1e3050; border:1px solid #304b7a; }
  .msg.assistant { align-self:flex-start; background:var(--panel); border:1px solid var(--border); font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:13px; }
  .composer { padding:12px 18px; background:var(--panel); border-top:1px solid var(--border); display:flex; gap:10px; align-items:flex-end; }
  textarea { flex:1; background:var(--panel2); color:var(--text); border:1px solid var(--border); border-radius:10px; padding:10px 12px; resize:vertical; min-height:46px; max-height:180px; font-family:inherit; font-size:14px; }
  button { background:var(--accent); color:#061217; border:none; border-radius:9px; padding:10px 14px; font-weight:700; cursor:pointer; font-size:13px; }
  button.sec { background:var(--panel2); color:var(--text); border:1px solid var(--border); font-weight:600; }
  button.danger { background:#e55353; color:#fff; }
  button:disabled { opacity:0.5; cursor:not-allowed; }
  aside { background:var(--panel); border-left:1px solid var(--border); padding:14px; overflow-y:auto; display:flex; flex-direction:column; gap:14px; }
  .card { background:var(--panel2); border:1px solid var(--border); border-radius:10px; padding:12px; display:flex; flex-direction:column; gap:8px; }
  .card h3 { margin:0; font-size:13px; color:var(--accent2); text-transform:uppercase; letter-spacing:0.6px; }
  .row { display:flex; gap:6px; align-items:center; }
  input[type=text], input[type=number], select { width:100%; background:var(--bg); color:var(--text); border:1px solid var(--border); border-radius:7px; padding:7px 9px; font-size:12px; }
  .note { font-size:11px; color:var(--muted); min-height:15px; }
  label { font-size:12px; color:var(--muted); display:flex; align-items:center; gap:6px; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span>NexusExpanse v4.1 Local Console <span style="font-size:11px;color:var(--muted);font-weight:400;">Raw UTF-8 · Zero Tokenizer</span></div>
  <div class="pills" id="statusPills">
    <span class="pill">Model <b id="pArch">...</b></span>
    <span class="pill">SHA <b id="pSha">...</b></span>
    <span class="pill">VRAM <b id="pVram">...</b> MiB</span>
    <span class="pill">O(1) State <b id="pState">2.625</b> MiB</span>
    <span class="pill">326Q <b id="p326q">ON</b></span>
    <span class="pill">Speed <b id="pBps">0</b> B/s</span>
    <span class="pill">Session <b id="pSess">default</b></span>
    <span class="pill">Cartridge <b id="pCart">none</b></span>
  </div>
</header>
<main>
  <section class="chat-col">
    <div id="messages">
      <div class="msg assistant">NexusExpanse v4.1 ready. 100% raw UTF-8 byte stream, 2.625 MiB O(1) DeltaNet state + Span-Paged-ReMem + Phase 326Q stack active.</div>
    </div>
    <div class="composer">
      <textarea id="promptBox" placeholder="Type a prompt (Shift+Enter for newline, Enter to send)..."></textarea>
      <button id="sendBtn" onclick="sendChat()">Send</button>
      <button id="stopBtn" class="danger" onclick="stopStream()" disabled>Stop</button>
    </div>
  </section>
  <aside>
    <div class="card">
      <h3>Model Selector</h3>
      <select id="modelSel">
        <option value="nexus-v4.1-324m-resmoe">v4.1 322.8M Top-2 ResMoE SFT (Default)</option>
        <option value="nexus-v4-125m">v4.0 124.5M Dense SFT (Fast Mode)</option>
        <option value="nexus-v4.1-324m-base">v4.1 322.8M Top-2 ResMoE Base</option>
        <option value="nexus-v4-125m-base">v4.0 124.5M Dense Base</option>
      </select>
      <button class="sec" onclick="switchModel()">Load Selected Checkpoint</button>
      <div class="note" id="modelNote"></div>
    </div>
    <div class="card">
      <h3>Generation &amp; Context Stack</h3>
      <div class="row">
        <label style="flex:1">Temp <input id="tempIn" type="number" step="0.1" min="0" max="2" value="0.0"></label>
        <label style="flex:1">Max B <input id="maxBIn" type="number" step="32" min="16" max="2048" value="256"></label>
      </div>
      <label><input id="rememChk" type="checkbox" checked> Span-Paged-ReMem Blend</label>
      <label><input id="q326Chk" type="checkbox" checked> Phase 326Q Stack (326D+326G+8B LUT)</label>
      <label><input id="norepChk" type="checkbox" checked> 16B Anti-Loop Guard</label>
    </div>
    <div class="card">
      <h3>O(1) Session Save / Resume</h3>
      <input id="sessName" type="text" value="default" placeholder="Session name" />
      <div class="row">
        <button class="sec" style="flex:1" onclick="saveSession()">Save</button>
        <button class="sec" style="flex:1" onclick="loadSession()">Resume</button>
        <button class="sec" onclick="resetSession()">Reset</button>
      </div>
      <div class="note" id="sessNote"></div>
    </div>
    <div class="card">
      <h3>Repo / File Indexer (Read-Only)</h3>
      <input id="indexPath" type="text" placeholder="/path/to/file_or_repo" />
      <button class="sec" onclick="indexPath()">Pre-Index into Span-Paged-ReMem</button>
      <div class="note" id="indexNote">Indexed: 0 B</div>
    </div>
    <div class="card">
      <h3>Hot-Swap Cartridge</h3>
      <input id="cartPath" type="text" placeholder="/path/to/cartridge.pt" />
      <div class="row">
        <button class="sec" style="flex:1" onclick="mountCartridge()">Mount</button>
        <button class="sec" style="flex:1" onclick="unmountCartridge()">Unmount</button>
      </div>
      <div class="note" id="cartNote">Active: none (0.0 unmount drift)</div>
    </div>
  </aside>
</main>
<script>
let abortCtrl = null;
async function refreshStatus() {
  try {
    const r = await fetch('/v1/nexus/status');
    const s = await r.json();
    document.getElementById('pArch').textContent = s.model_id || s.arch || 'n/a';
    document.getElementById('pSha').textContent = s.snapshot_sha12 || 'n/a';
    document.getElementById('pVram').textContent = s.vram_reserved_mib;
    document.getElementById('pState').textContent = s.state_o1_mib;
    document.getElementById('p326q').textContent = document.getElementById('q326Chk').checked ? 'ON' : 'Fixed-4B';
    document.getElementById('pBps').textContent = s.last_decode_bps;
    document.getElementById('pSess').textContent = s.active_session;
    document.getElementById('pCart').textContent = s.active_cartridge || 'none';
    document.getElementById('indexNote').textContent = `Indexed: ${s.indexed_bytes} B (${s.indexed_files} files)`;
  } catch (e) {}
}
async function switchModel() {
  const model = document.getElementById('modelSel').value;
  document.getElementById('modelNote').textContent = 'Switching checkpoint...';
  const r = await fetch('/v1/nexus/model', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({model})});
  const d = await r.json();
  document.getElementById('modelNote').textContent = d.error ? d.error : `Active: ${d.model_id} (${d.snapshot_sha12})`;
  refreshStatus();
}
function addMsg(role, text) {
  const el = document.createElement('div');
  el.className = 'msg ' + role;
  el.textContent = text;
  const box = document.getElementById('messages');
  box.appendChild(el);
  box.scrollTop = box.scrollHeight;
  return el;
}
function stopStream() { if (abortCtrl) abortCtrl.abort(); }
async function sendChat() {
  const box = document.getElementById('promptBox');
  const txt = box.value;
  if (!txt.trim()) return;
  box.value = '';
  addMsg('user', txt);
  const outEl = addMsg('assistant', '');
  document.getElementById('sendBtn').disabled = true;
  document.getElementById('stopBtn').disabled = false;
  abortCtrl = new AbortController();
  try {
    const resp = await fetch('/v1/chat/completions', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      signal: abortCtrl.signal,
      body: JSON.stringify({
        model: document.getElementById('modelSel').value,
        stream: true,
        temperature: parseFloat(document.getElementById('tempIn').value || '0'),
        max_tokens: parseInt(document.getElementById('maxBIn').value || '256', 10),
        use_remem: document.getElementById('rememChk').checked,
        use_326q: document.getElementById('q326Chk').checked,
        no_repeat_ngram: document.getElementById('norepChk').checked ? 16 : 0,
        messages: [{role: 'user', content: txt}]
      })
    });
    const reader = resp.body.getReader();
    const dec = new TextDecoder('utf-8');
    let buf = '';
    while (true) {
      const {value, done} = await reader.read();
      if (done) break;
      buf += dec.decode(value, {stream: true});
      const lines = buf.split('\n');
      buf = lines.pop();
      for (const ln of lines) {
        if (!ln.startsWith('data: ')) continue;
        const payload = ln.slice(6).trim();
        if (payload === '[DONE]') break;
        const obj = JSON.parse(payload);
        const delta = obj.choices?.[0]?.delta?.content || '';
        if (delta) {
          outEl.textContent += delta;
          document.getElementById('messages').scrollTop = document.getElementById('messages').scrollHeight;
        }
      }
    }
  } catch (e) {
    if (e.name !== 'AbortError') outEl.textContent += '\n[Error: ' + e.message + ']';
  } finally {
    document.getElementById('sendBtn').disabled = false;
    document.getElementById('stopBtn').disabled = true;
    abortCtrl = null;
    refreshStatus();
  }
}
async function saveSession() {
  const name = document.getElementById('sessName').value.trim() || 'default';
  const r = await fetch('/v1/nexus/session/save', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({name})});
  const d = await r.json();
  document.getElementById('sessNote').textContent = `Saved ${d.name} (${d.state_o1_mib} MiB, pos=${d.position})`;
  refreshStatus();
}
async function loadSession() {
  const name = document.getElementById('sessName').value.trim() || 'default';
  const r = await fetch('/v1/nexus/session/load', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({name})});
  const d = await r.json();
  document.getElementById('sessNote').textContent = d.error ? d.error : `Resumed ${d.name} (pos=${d.position})`;
  refreshStatus();
}
async function resetSession() {
  await fetch('/v1/nexus/session/reset', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({clear_index:false})});
  document.getElementById('sessNote').textContent = 'State reset (O(1) cleared)';
  refreshStatus();
}
async function indexPath() {
  const path = document.getElementById('indexPath').value.trim();
  if (!path) return;
  const r = await fetch('/v1/nexus/index', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({path})});
  const d = await r.json();
  document.getElementById('indexNote').textContent = d.error ? d.error : `Indexed ${d.bytes_indexed} B (${d.files_indexed} files)`;
  refreshStatus();
}
async function mountCartridge() {
  const path = document.getElementById('cartPath').value.trim();
  if (!path) return;
  const r = await fetch('/v1/nexus/cartridge', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action:'mount', path})});
  const d = await r.json();
  document.getElementById('cartNote').textContent = d.error ? d.error : `Mounted ${d.cartridge} (${d.tensors_patched} tensors)`;
  refreshStatus();
}
async function unmountCartridge() {
  const r = await fetch('/v1/nexus/cartridge', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({action:'unmount'})});
  const d = await r.json();
  document.getElementById('cartNote').textContent = `Unmounted ${d.previous_cartridge || 'none'} (0.0 drift)`;
  refreshStatus();
}
document.getElementById('promptBox').addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendChat(); }
});
refreshStatus();
setInterval(refreshStatus, 4000);
</script>
</body>
</html>
"""


def _format_messages(messages: list[dict], *, raw_prompt: bool = False) -> bytes:
    if raw_prompt and len(messages) == 1:
        return str(messages[0].get("content", "")).encode("utf-8")
    if len(messages) == 1 and messages[0].get("role") == "user":
        return str(messages[0].get("content", "")).encode("utf-8")
    parts = []
    for m in messages:
        role = m.get("role", "user")
        tag = "User" if role == "user" else ("Assistant" if role == "assistant" else "System")
        parts.append(f"{tag}: {m.get('content', '')}")
    parts.append("Assistant:")
    return ("\n\n".join(parts) + " ").encode("utf-8")


class NexusV4HTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True

    def __init__(self, server_address, session: V4BitExactFastSession, session_dir: Path = DEFAULT_SESSION_DIR):
        self.session = session
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=True)
        self.gpu_lock = threading.Lock()
        super().__init__(server_address, NexusV4Handler)


class NexusV4Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def _send_json(self, code: int, obj: dict) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict:
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def do_OPTIONS(self):
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        srv: NexusV4HTTPServer = self.server  # type: ignore[assignment]
        if self.path in ("/", "/index.html"):
            raw = BROWSER_UI_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if self.path == "/v1/nexus/status":
            with srv.gpu_lock:
                self._send_json(200, srv.session.status_dict())
            return
        if self.path == "/v1/models":
            with srv.gpu_lock:
                st = srv.session.status_dict()
            models_list = [
                {
                    "id": st["model_id"],
                    "object": "model",
                    "owned_by": "nexus-expanse",
                    "arch": st["arch"],
                    "snapshot_sha12": st["snapshot_sha12"],
                    "active": True,
                }
            ]
            for mid, mp in MODEL_PRESETS.items():
                if mid != st["model_id"] and mp.is_file():
                    models_list.append({
                        "id": mid,
                        "object": "model",
                        "owned_by": "nexus-expanse",
                        "snapshot_path": str(mp),
                        "active": False,
                    })
            self._send_json(200, {"object": "list", "data": models_list})
            return
        self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})

    def do_POST(self):
        srv: NexusV4HTTPServer = self.server  # type: ignore[assignment]
        try:
            body = self._read_json()
        except Exception as exc:
            self._send_json(400, {"error": f"Invalid JSON: {exc}"})
            return

        if self.path == "/v1/nexus/model":
            target_path = body.get("path") or body.get("checkpoint")
            preset = body.get("model")
            if not target_path and preset in MODEL_PRESETS:
                target_path = str(MODEL_PRESETS[preset])
            if not target_path:
                self._send_json(400, {"error": "Provide 'model' preset or 'checkpoint'/'path'"})
                return
            try:
                with srv.gpu_lock:
                    res = srv.session.switch_checkpoint(target_path)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if self.path == "/v1/nexus/session/save":
            name = str(body.get("name", "default")).strip() or "default"
            path = Path(body["path"]) if body.get("path") else (srv.session_dir / f"{name}.v4sess.pt")
            with srv.gpu_lock:
                res = srv.session.save_session(path, name=name)
            self._send_json(200, res)
            return

        if self.path == "/v1/nexus/session/load":
            name = str(body.get("name", "default")).strip() or "default"
            path = Path(body["path"]) if body.get("path") else (srv.session_dir / f"{name}.v4sess.pt")
            if not path.is_file():
                self._send_json(404, {"error": f"Session file not found: {path}"})
                return
            with srv.gpu_lock:
                res = srv.session.load_session(path)
            self._send_json(200, res)
            return

        if self.path == "/v1/nexus/session/reset":
            clear_index = bool(body.get("clear_index", False))
            with srv.gpu_lock:
                srv.session.reset_state(clear_index=clear_index)
                st = srv.session.status_dict()
            self._send_json(200, {"status": "RESET", "clear_index": clear_index, **st})
            return

        if self.path == "/v1/nexus/index":
            target = body.get("path")
            if not target:
                self._send_json(400, {"error": "Missing 'path'"})
                return
            max_b = int(body.get("max_total_bytes", 2_000_000))
            try:
                with srv.gpu_lock:
                    res = srv.session.index_local_path(target, max_total_bytes=max_b)
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if self.path == "/v1/nexus/cartridge":
            action = str(body.get("action", "status")).lower()
            try:
                with srv.gpu_lock:
                    if action == "mount":
                        if not body.get("path"):
                            self._send_json(400, {"error": "Missing cartridge 'path'"})
                            return
                        res = srv.session.mount_cartridge(body["path"], alpha=float(body.get("alpha", 1.0)))
                    elif action == "unmount":
                        res = srv.session.unmount_cartridge()
                    else:
                        res = {"status": "OK", "active_cartridge": srv.session.active_cartridge}
                self._send_json(200, res)
            except Exception as exc:
                self._send_json(400, {"error": str(exc)})
            return

        if self.path == "/v1/chat/completions":
            messages = body.get("messages", [])
            if not messages:
                self._send_json(400, {"error": "Missing 'messages'"})
                return
            raw_prompt = bool(body.get("raw_prompt", False))
            prompt_bytes = _format_messages(messages, raw_prompt=raw_prompt)
            max_bytes = int(body.get("max_tokens", body.get("max_bytes", 256)))
            temperature = float(body.get("temperature", 0.0))
            top_p = float(body.get("top_p", 0.9))
            no_repeat = int(body.get("no_repeat_ngram", 0))
            use_remem = bool(body.get("use_remem", True))
            use_326q = body.get("use_326q", None)
            if use_326q is not None:
                use_326q = bool(use_326q)
            reset_before = bool(body.get("reset_before", True))
            stream = bool(body.get("stream", False))
            seed = body.get("seed")
            stop_raw = body.get("stop")
            stop_bytes = [s.encode("utf-8") for s in ([stop_raw] if isinstance(stop_raw, str) else (stop_raw or []))]
            req_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
            created = int(time.time())
            active_model_id = srv.session.model.model_id

            if not stream:
                with srv.gpu_lock:
                    out_b = bytearray()
                    for b in srv.session.generate_bytes_stream(
                        prompt_bytes,
                        max_bytes=max_bytes,
                        temperature=temperature,
                        top_p=top_p,
                        no_repeat_ngram=no_repeat,
                        use_remem=use_remem,
                        use_326q=use_326q,
                        reset_before=reset_before,
                        stop_bytes=stop_bytes,
                        seed=seed,
                    ):
                        out_b.append(b)
                    bps = srv.session.last_decode_bps
                text = out_b.decode("utf-8", errors="replace")
                self._send_json(
                    200,
                    {
                        "id": req_id,
                        "object": "chat.completion",
                        "created": created,
                        "model": active_model_id,
                        "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                        "usage": {"prompt_bytes": len(prompt_bytes), "completion_bytes": len(out_b), "bytes_per_sec": bps},
                    },
                )
                return

            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            chunker = UTF8StreamChunker()
            with srv.gpu_lock:
                emitted_n = 0
                for b in srv.session.generate_bytes_stream(
                    prompt_bytes,
                    max_bytes=max_bytes + 3,
                    temperature=temperature,
                    top_p=top_p,
                    no_repeat_ngram=no_repeat,
                    use_remem=use_remem,
                    use_326q=use_326q,
                    reset_before=reset_before,
                    stop_bytes=stop_bytes,
                    seed=seed,
                ):
                    emitted_n += 1
                    piece = chunker.feed_byte(b)
                    if piece:
                        ev = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": active_model_id,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": None}],
                        }
                        self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                        self.wfile.flush()
                    if emitted_n >= max_bytes and not chunker.has_pending():
                        break
                tail = chunker.flush()
                if tail:
                    ev = {
                        "id": req_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": active_model_id,
                        "choices": [{"index": 0, "delta": {"content": tail}, "finish_reason": None}],
                    }
                    self.wfile.write(f"data: {json.dumps(ev, ensure_ascii=False)}\n\n".encode("utf-8"))
                done_ev = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": active_model_id,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                }
                self.wfile.write(f"data: {json.dumps(done_ev)}\n\n".encode("utf-8"))
                self.wfile.write(b"data: [DONE]\n\n")
                self.wfile.flush()
            self.close_connection = True
            return

        self._send_json(404, {"error": f"Unknown endpoint: {self.path}"})


def resolve_default_snapshot(override: str | None = None) -> Path:
    if override:
        if override in MODEL_PRESETS:
            return MODEL_PRESETS[override]
        return Path(override)
    for cand in (DEFAULT_V41_SFT_SNAP, DEFAULT_V41_BASE_SNAP, DEFAULT_V40_SFT_SNAP, DEFAULT_V40_BASE_SNAP):
        if cand.is_file():
            return cand
    return DEFAULT_V41_SFT_SNAP


def run_server(
    checkpoint: str | None = None,
    host: str = "127.0.0.1",
    port: int = 8765,
    device: str = "cuda",
    use_326q: bool = True,
) -> None:
    snap = resolve_default_snapshot(checkpoint)
    sess = V4BitExactFastSession(snap, device=device, use_326q_default=use_326q)
    srv = NexusV4HTTPServer((host, port), sess)

    def _handle_sigterm(signum, frame):
        threading.Thread(target=srv.shutdown, daemon=True).start()

    try:
        signal.signal(signal.SIGTERM, _handle_sigterm)
    except Exception:
        pass
    print(
        f"NexusExpanse Local Server listening at http://{host}:{port}/ | model={sess.model.model_id} | "
        f"snap={snap.name} ({sess.snapshot_sha256[:12]}) | 326Q={'ON' if use_326q else 'OFF(Fixed-4B)'} | O(1)={sess.state_o1_mib} MiB",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        sess.close()


def main() -> int:
    ap = argparse.ArgumentParser(description="NexusExpanse v4.1 / v4.0 Unified Local Server + Browser UI")
    ap.add_argument("--checkpoint", "--snapshot", dest="checkpoint", default=None, help="Path or preset (nexus-v4.1-324m-resmoe | nexus-v4-125m)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no-326q", action="store_true", help="Disable Phase 326Q stack (use baseline Fixed-4B ReMem)")
    args = ap.parse_args()
    run_server(args.checkpoint, args.host, args.port, args.device, use_326q=not args.no_326q)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
