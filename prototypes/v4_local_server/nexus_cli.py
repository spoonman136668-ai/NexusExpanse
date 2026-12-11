"""Thin CLI (`nexus_cli.py`) for NexusExpanse v4.1 / v4.0 Unified Local Server.

Commands:
  serve [--checkpoint PATH|PRESET] [--host 127.0.0.1] [--port 8765] [--device cuda] [--no-326q]
  chat  [PROMPT] [--url http://127.0.0.1:8765] [--temp 0.0] [--max-bytes 256] [--no-326q]
  index <path> [--url http://127.0.0.1:8765]
  status [--url http://127.0.0.1:8765]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import urllib.request

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))


def _http_json(url: str, payload: dict | None = None) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read().decode("utf-8"))


def cmd_serve(args) -> int:
    from nexus_v4_server import run_server
    run_server(
        checkpoint=args.checkpoint,
        host=args.host,
        port=args.port,
        device=args.device,
        use_326q=not args.no_326q,
    )
    return 0


def cmd_status(args) -> int:
    res = _http_json(f"{args.url.rstrip('/')}/v1/nexus/status")
    print(json.dumps(res, indent=2))
    return 0


def cmd_index(args) -> int:
    res = _http_json(f"{args.url.rstrip('/')}/v1/nexus/index", {"path": str(Path(args.path).resolve())})
    print(json.dumps(res, indent=2))
    return 0


def _stream_once(url: str, prompt: str, temp: float, max_bytes: int, use_326q: bool) -> None:
    payload = {
        "model": "nexus-v4.1-324m-resmoe",
        "stream": True,
        "temperature": temp,
        "max_tokens": max_bytes,
        "use_326q": use_326q,
        "messages": [{"role": "user", "content": prompt}],
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=300) as resp:
        for raw_ln in resp:
            ln = raw_ln.decode("utf-8", errors="replace").strip()
            if not ln.startswith("data: "):
                continue
            body = ln[6:]
            if body == "[DONE]":
                break
            obj = json.loads(body)
            delta = obj.get("choices", [{}])[0].get("delta", {}).get("content", "")
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
    print("", flush=True)


def cmd_chat(args) -> int:
    use_326q = not args.no_326q
    if args.prompt:
        _stream_once(args.url, " ".join(args.prompt), args.temp, args.max_bytes, use_326q)
        return 0
    print(f"Interactive NexusExpanse v4.1 CLI connected to {args.url} (326Q={'ON' if use_326q else 'OFF'}, 'exit' to quit)")
    while True:
        try:
            q = input("nexus> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if not q or q.lower() in {"exit", "quit"}:
            return 0
        _stream_once(args.url, q, args.temp, args.max_bytes, use_326q)


def main() -> int:
    ap = argparse.ArgumentParser(prog="nexus", description="Thin CLI for NexusExpanse v4.1 / v4.0 Local Server")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_srv = sub.add_parser("serve", help="Start unified local server + built-in Browser UI")
    p_srv.add_argument("--checkpoint", "--snapshot", dest="checkpoint", default=None)
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8765)
    p_srv.add_argument("--device", default="cuda")
    p_srv.add_argument("--no-326q", action="store_true", help="Disable Phase 326Q stack (use baseline Fixed-4B)")
    p_srv.set_defaults(func=cmd_serve)

    p_chat = sub.add_parser("chat", help="Stream chat completions from running server")
    p_chat.add_argument("prompt", nargs="*")
    p_chat.add_argument("--url", default="http://127.0.0.1:8765")
    p_chat.add_argument("--temp", type=float, default=0.0)
    p_chat.add_argument("--max-bytes", type=int, default=256)
    p_chat.add_argument("--no-326q", action="store_true")
    p_chat.set_defaults(func=cmd_chat)

    p_idx = sub.add_parser("index", help="Read-only pre-index a local file or repo into Span-Paged-ReMem")
    p_idx.add_argument("path")
    p_idx.add_argument("--url", default="http://127.0.0.1:8765")
    p_idx.set_defaults(func=cmd_index)

    p_st = sub.add_parser("status", help="Show live server model SHA, arch, 326Q, VRAM, O(1) state, and B/s")
    p_st.add_argument("--url", default="http://127.0.0.1:8765")
    p_st.set_defaults(func=cmd_status)

    args = ap.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
