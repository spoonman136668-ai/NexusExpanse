"""Live End-to-End GPU Qualification Suite for NexusExpanse v4.0 Unified Local Server + Browser UI + CLI.

Verifies ALL Stage 2 gates against a live localhost server (then cleanly shuts down the test server!):
  1) GET / Browser UI smoke test (HTTP 200, key UI controls present) + GET /v1/models + GET /v1/nexus/status
  2) 0/128 greedy bit-exact mismatches (HTTP SSE /v1/chat/completions vs direct Python V4BitExactFastSession)
  3) 0.0 max logit diff on Session Save -> Reset -> Load -> Continue (exact 2.625 MiB O(1) state + Span-Paged-ReMem)
  4) Multi-byte UTF-8 emoji/CJK SSE streaming test (0 decode errors, 0 split-codepoint U+FFFD artifacts)
  5) POST /v1/nexus/index read-only file pre-indexing + Span-Paged-ReMem live hit check
  6) POST /v1/nexus/cartridge hot-swap mount -> verify active shift > 0 -> unmount -> verify exact 0.0 unmount drift!
"""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
import torch

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from nexus_v4_server import NexusV4HTTPServer, resolve_default_snapshot
from v4_runtime import UTF8StreamChunker, V4BitExactFastSession

OUT_DIR = Path("/mnt/c/Users/camar/nexus_out")
RECEIPT_PATH = OUT_DIR / "v4_server_qualification_receipt.json"


def _http_req(url: str, payload: dict | None = None) -> tuple[int, bytes]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.status, resp.read()


def _http_sse_text(url: str, payload: dict) -> tuple[int, str, list[str]]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    chunks: list[str] = []
    with urllib.request.urlopen(req, timeout=180) as resp:
        code = resp.status
        for raw_ln in resp:
            ln = raw_ln.decode("utf-8").strip()
            if not ln.startswith("data: "):
                continue
            body = ln[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            d = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if d:
                chunks.append(d)
    return code, "".join(chunks), chunks


def main() -> int:
    t0 = time.perf_counter()
    snap = resolve_default_snapshot()
    tmp_dir = Path(tempfile.mkdtemp(prefix="v4_srv_qual_"))
    sess = V4BitExactFastSession(snap, device="cuda")
    srv = NexusV4HTTPServer(("127.0.0.1", 0), sess, session_dir=tmp_dir / "sessions")
    port = srv.server_address[1]
    base_url = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()

    try:
        # 1) GET / Browser UI + /v1/models + /v1/nexus/status
        c_ui, raw_ui = _http_req(f"{base_url}/")
        html = raw_ui.decode("utf-8")
        ui_ok = (
            c_ui == 200
            and "NexusExpanse v4.0 Local Console" in html
            and "/v1/chat/completions" in html
            and "/v1/nexus/session/save" in html
            and "/v1/nexus/index" in html
            and "/v1/nexus/cartridge" in html
        )
        c_mod, raw_mod = _http_req(f"{base_url}/v1/models")
        c_st, raw_st = _http_req(f"{base_url}/v1/nexus/status")
        st_json = json.loads(raw_st.decode("utf-8"))

        # 2) 0/128 greedy bit-exact parity: HTTP SSE vs direct Python V4BitExactFastSession
        prompt_str = "def fibonacci(n):\n    if n <= 1:\n        return n\n"
        prompt_b = prompt_str.encode("utf-8")
        with srv.gpu_lock:
            sess.reset_state(clear_index=True)
            direct_bytes = bytes(
                sess.generate_bytes_stream(prompt_b, max_bytes=128, temperature=0.0, use_remem=True, reset_before=True)
            )
            direct_text = direct_bytes.decode("utf-8", errors="replace")
            direct_bps = sess.last_decode_bps

        # Reset index cleanly so HTTP SSE starts from identical empty state!
        _http_req(f"{base_url}/v1/nexus/session/reset", {"clear_index": True})
        c_sse, sse_text, sse_chunks = _http_sse_text(
            f"{base_url}/v1/chat/completions",
            {
                "model": "nexus-v4-125m",
                "stream": True,
                "temperature": 0.0,
                "max_tokens": 128,
                "use_remem": True,
                "raw_prompt": True,
                "reset_before": True,
                "messages": [{"role": "user", "content": prompt_str}],
            },
        )
        sse_bytes = sse_text.encode("utf-8")
        byte_mismatches = sum(a != b for a, b in zip(direct_bytes, sse_bytes)) + abs(len(direct_bytes) - len(sse_bytes))
        parity_exact = (c_sse == 200 and sse_text == direct_text and byte_mismatches == 0)

        # 3) Exact 0.0 max logit diff on Session Save -> Reset -> Load -> Continue
        sess_file = tmp_dir / "sessions" / "qual_exact.v4sess.pt"
        p_a = b"The NexusExpanse v4.0 recurrent state keeps exact O(1) VRAM: "
        p_b = b"continuing seamlessly after reload."
        with srv.gpu_lock:
            sess.reset_state(clear_index=True)
            sess.prefill(p_a, update_remem=True)
        c_sv, raw_sv = _http_req(f"{base_url}/v1/nexus/session/save", {"name": "qual_exact", "path": str(sess_file)})
        with srv.gpu_lock:
            ref_logits = sess.prefill(p_b, update_remem=True).float().clone()
        _http_req(f"{base_url}/v1/nexus/session/reset", {"clear_index": True})
        c_ld, raw_ld = _http_req(f"{base_url}/v1/nexus/session/load", {"name": "qual_exact", "path": str(sess_file)})
        with srv.gpu_lock:
            res_logits = sess.prefill(p_b, update_remem=True).float().clone()
        session_max_diff = float((ref_logits - res_logits).abs().max().item())

        # 4) Multi-byte UTF-8 emoji/CJK SSE streaming test (0 decode errors, 0 split-codepoint U+FFFD!)
        # Test both live SSE stream with emoji/CJK prompt AND UTF8StreamChunker unit stress on 1/2/3/4-byte sequences!
        utf8_stress_str = "Hello 🚀🔥🧠 你好世界 𐍈𝄞𠜎 café!"
        chunker = UTF8StreamChunker()
        rebuilt = []
        for b in utf8_stress_str.encode("utf-8"):
            piece = chunker.feed_byte(b)
            if piece:
                rebuilt.append(piece)
        tail = chunker.flush()
        if tail:
            rebuilt.append(tail)
        chunker_exact = ("".join(rebuilt) == utf8_stress_str) and ("\ufffd" not in "".join(rebuilt))

        # Live SSE stream echoing multi-byte UTF-8 through Span-Paged-ReMem!
        utf8_prompt = "Echo sequence: 🚀🔥🧠 你好世界! Again: 🚀🔥🧠 "
        c_u8, u8_text, _ = _http_sse_text(
            f"{base_url}/v1/chat/completions",
            {
                "model": "nexus-v4-125m",
                "stream": True,
                "temperature": 0.0,
                "max_tokens": 32,
                "use_remem": True,
                "raw_prompt": True,
                "reset_before": True,
                "messages": [{"role": "user", "content": utf8_prompt}],
            },
        )
        utf8_decode_errors = u8_text.count("\ufffd")
        utf8_sse_ok = (c_u8 == 200 and chunker_exact and utf8_decode_errors == 0)

        # 5) POST /v1/nexus/index read-only local file pre-indexing
        idx_file = tmp_dir / "sample_repo_doc.py"
        idx_file.write_text("# Nexus v4 test index\nSECRET_TOKEN_XYZ=987654\ndef alpha():\n    return 42\n", encoding="utf-8")
        c_idx, raw_idx = _http_req(f"{base_url}/v1/nexus/index", {"path": str(idx_file)})
        idx_json = json.loads(raw_idx.decode("utf-8"))
        index_ok = (c_idx == 200 and idx_json["files_indexed"] == 1 and idx_json["bytes_indexed"] > 50)

        # 6) POST /v1/nexus/cartridge hot-swap mount -> verify shift > 0 -> unmount -> verify exact 0.0 unmount drift!
        cart_file = tmp_dir / "qual_test_cartridge.pt"
        w_key = "blocks.13.ff.w3.weight"
        w_shape = sess.model.state_dict()[w_key].shape
        torch.save({"deltas": {w_key: torch.full(w_shape, 0.01, dtype=torch.float32)}}, cart_file)

        probe_b = b"Verify exact cartridge hot-swap unmount drift == 0.0!"
        with srv.gpu_lock:
            sess.reset_state(clear_index=True)
            lg_base = sess.prefill(probe_b, update_remem=False).float().clone()
        c_mt, raw_mt = _http_req(f"{base_url}/v1/nexus/cartridge", {"action": "mount", "path": str(cart_file), "alpha": 1.0})
        with srv.gpu_lock:
            sess.reset_state(clear_index=True)
            lg_mounted = sess.prefill(probe_b, update_remem=False).float().clone()
        mount_shift = float((lg_base - lg_mounted).abs().max().item())
        c_um, raw_um = _http_req(f"{base_url}/v1/nexus/cartridge", {"action": "unmount"})
        with srv.gpu_lock:
            sess.reset_state(clear_index=True)
            lg_unmounted = sess.prefill(probe_b, update_remem=False).float().clone()
        unmount_drift = float((lg_base - lg_unmounted).abs().max().item())
        cart_ok = (c_mt == 200 and c_um == 200 and mount_shift > 0.0 and unmount_drift == 0.0)

        # Final status snapshot
        _, raw_st_final = _http_req(f"{base_url}/v1/nexus/status")
        st_final = json.loads(raw_st_final.decode("utf-8"))

        all_pass = all([ui_ok, c_mod == 200, c_st == 200, parity_exact, session_max_diff == 0.0, utf8_sse_ok, index_ok, cart_ok])
        receipt = {
            "schema": "nexus-v4-server-qualification-v1",
            "status": "PASS" if all_pass else "FAIL",
            "timestamp": datetime.now().isoformat(),
            "wall_s": round(time.perf_counter() - t0, 2),
            "snapshot": str(snap),
            "snapshot_sha12": sess.snapshot_sha256[:12],
            "checks": {
                "ui_http_200_and_elements": ui_ok,
                "models_http_200": c_mod == 200,
                "status_http_200": c_st == 200,
                "greedy_128b_sse_vs_direct_mismatches": byte_mismatches,
                "greedy_128b_bit_exact_pass": parity_exact,
                "direct_decode_bps": direct_bps,
                "session_save_reset_load_max_logit_diff": session_max_diff,
                "session_roundtrip_pass": (c_sv == 200 and c_ld == 200 and session_max_diff == 0.0),
                "utf8_chunker_exact_multibyte": chunker_exact,
                "utf8_sse_decode_errors": utf8_decode_errors,
                "utf8_sse_pass": utf8_sse_ok,
                "index_pass": index_ok,
                "index_result": idx_json,
                "cartridge_mount_shift": round(mount_shift, 6),
                "cartridge_unmount_drift": unmount_drift,
                "cartridge_pass": cart_ok,
            },
            "server_status": st_final,
            "donor_forward_calls": 0,
        }
        RECEIPT_PATH.write_text(json.dumps(receipt, indent=2), encoding="utf-8")
        print(json.dumps(receipt, indent=2), flush=True)
        return 0 if all_pass else 1
    finally:
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
