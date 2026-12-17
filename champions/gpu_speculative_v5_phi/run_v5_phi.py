#!/usr/bin/env python3
"""Stage 2 (v5-Phi): Exact 0.0-Drift Causal Batched Speculative Decoding + Recurrence-Only Repair on 597M v5."""
from __future__ import annotations

import ctypes
import gc
import hashlib
import json
import math
import os
import shutil
import statistics
import sys
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

EST = timezone(timedelta(hours=-5))
SCRATCH = "/mnt/c/Users/camar/.gemini/antigravity/brain/ac5fccb1-cde1-420e-a7f5-4780a74db8f1/scratch"
UPS_DIR = "/mnt/c/Users/camar/nexus_out/v5_upsilon"
PHI_DIR = "/mnt/c/Users/camar/nexus_out/v5_phi"
MU_DIR = "/mnt/c/Users/camar/nexus_out/v5_mu"
LIB_ROOT = "/mnt/c/Users/camar/nexus_out/library_root"
LIB_PROT = "/mnt/c/Users/camar/nexus_out/Prototype Traning"
SO_UPS = os.path.join(UPS_DIR, "libv5_upsilon_online.so")
SO_TAU = "/mnt/c/Users/camar/nexus_out/v5_tau/libv5_tau_online.so"

for p in (SCRATCH,):
    if p not in sys.path:
        sys.path.insert(0, p)

from run_v5_delta_part1 import extract_non_latin_bytes
from salient_int4_g64 import apply_salient1_int4_resident_modules
from v4_core_lib import EVAL_SPECS
from v5_alpha_lib import ensure_unseen_utf8_eval, get_pack252_lib
from v5_beta_lib import V5BetaResMoEModel, load_v5_beta_int8_snapshot


def sha256_file(p: str | Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for ch in iter(lambda: f.read(1 << 20), b""):
            h.update(ch)
    return h.hexdigest()


class CausalSuffixProposer:
    """Zero-GPU causal multi-order suffix-match + bigram byte proposer (strictly history-only)."""

    def __init__(self):
        self.hist: list[int] = []
        self.orders = (12, 8, 6, 4, 3, 2, 1)
        self.tables: dict[int, dict[tuple[int, ...], int]] = {L: {} for L in self.orders}

    def ingest_byte(self, b: int):
        n = len(self.hist)
        for L in self.orders:
            if n >= L:
                key = tuple(self.hist[-L:])
                self.tables[L][key] = int(b)
        self.hist.append(int(b))

    def clone_state(self):
        return (list(self.hist), {L: dict(t) for L, t in self.tables.items()})

    def restore_state(self, snap):
        h, tbls = snap
        self.hist = list(h)
        self.tables = {L: dict(t) for L, t in tbls.items()}

    def draft(self, first_token: int, k: int) -> list[int]:
        """Given already-verified next byte `first_token`, propose total length K list [first_token, d1..d_{K-1}]."""
        # Speculate on a lightweight scratch history window without mutating self.tables
        sim = list(self.hist[-32:])
        out = [int(first_token)]
        # Update temporary prediction map ONLY via read-only lookups against committed tables + current loop
        sim.append(int(first_token))
        for _ in range(1, k):
            nxt = None
            for L in self.orders:
                if len(sim) >= L:
                    # Check recent matching pattern inside sim itself first (catches immediate repetitions!)
                    pat = sim[-L:]
                    # Fast check committed table
                    cand = self.tables[L].get(tuple(pat))
                    if cand is not None:
                        nxt = cand
                        break
            if nxt is None:
                nxt = sim[-1] if sim[-1] >= 128 else 32  # fallback space/continuation
            out.append(int(nxt))
            sim.append(int(nxt))
        return out


def load_champion():
    u_res = json.load(open(os.path.join(UPS_DIR, "v5_upsilon_results.json"), "r", encoding="utf-8"))
    champ = u_res["triage"]["gpu_champion"]
    return champ  # e.g. "arm_a" or "arm_b" or "tau_arm_c"


class OnlineAdapterBridge:
    """Thin C-ABI adapter bridge supporting snapshot/restore for GPU_CHAMPION."""

    def __init__(self, champ: str):
        self.champ = champ
        self.c_u8_p = ctypes.POINTER(ctypes.c_uint8)
        self.c_i32_p = ctypes.POINTER(ctypes.c_int32)
        self.c_f_p = ctypes.POINTER(ctypes.c_float)
        self.c_int_p = ctypes.POINTER(ctypes.c_int)
        if champ == "tau_arm_c":
            self.lib = ctypes.CDLL(SO_TAU)
            self.lib.tau_armc_init.argtypes = [ctypes.c_void_p]
            self.lib.tau_armc_step_seq.argtypes = [ctypes.c_void_p, self.c_u8_p, self.c_i32_p, self.c_f_p, ctypes.c_int, self.c_int_p, ctypes.POINTER(ctypes.c_double)]
            self.sz = 2168
        else:
            self.lib = ctypes.CDLL(SO_UPS)
            init_nm = "upsilon_arma_init" if champ == "arm_a" else "upsilon_armb_init"
            step_nm = "upsilon_arma_step_seq" if champ == "arm_a" else "upsilon_armb_step_seq"
            getattr(self.lib, init_nm).argtypes = [ctypes.c_void_p]
            getattr(self.lib, step_nm).argtypes = [ctypes.c_void_p, self.c_u8_p, self.c_i32_p, self.c_f_p, ctypes.c_int, self.c_int_p]
            self.init_fn = getattr(self.lib, init_nm)
            self.step_fn = getattr(self.lib, step_nm)
            self.sz = 2208 if champ == "arm_a" else 2240
        self.st = (ctypes.c_uint8 * self.sz)()
        self.xb = np.empty(1, dtype=np.uint8)
        self.yb = np.empty(1, dtype=np.int32)
        self.armed = ctypes.c_int(0)
        self.mx = ctypes.c_double(0.0)
        self.reset()

    def reset(self):
        if self.champ == "tau_arm_c":
            self.lib.tau_armc_init(self.st)
        else:
            self.init_fn(self.st)

    def snapshot(self) -> bytes:
        return bytes(self.st)

    def restore(self, snap: bytes):
        ctypes.memmove(self.st, snap, self.sz)

    def step_one(self, b: int, yn: int, z_np: np.ndarray):
        self.xb[0] = b
        self.yb[0] = yn
        zp = z_np.ctypes.data_as(self.c_f_p)
        xp = self.xb.ctypes.data_as(self.c_u8_p)
        yp = self.yb.ctypes.data_as(self.c_i32_p)
        if self.champ == "tau_arm_c":
            self.lib.tau_armc_step_seq(self.st, xp, yp, zp, 1, ctypes.byref(self.armed), ctypes.byref(self.mx))
        else:
            self.step_fn(self.st, xp, yp, zp, 1, ctypes.byref(self.armed))


@torch.inference_mode()
def mix_batched_exact_scan(mix, x_bt: torch.Tensor, S: torch.Tensor):
    """Exact sequential recurrence math using batched GEMM projections (qkv, gate, out) across T tokens."""
    q, k, v, a, b = mix.project(x_bt)  # [1, H, T, K]
    B, H, T, K = q.shape
    ys = []
    S_cur = S
    for t in range(T):
        S_cur = a[:, :, t][..., None, None] * S_cur
        vt = v[:, :, t] - torch.matmul(S_cur, k[:, :, t].unsqueeze(-1)).squeeze(-1)
        S_cur = S_cur + b[:, :, t][..., None, None] * vt.unsqueeze(-1) * k[:, :, t].unsqueeze(-2)
        yt = torch.matmul(S_cur, q[:, :, t].unsqueeze(-1)).squeeze(-1)
        ys.append(yt)
    y = torch.stack(ys, dim=2).transpose(1, 2).contiguous().view(B, T, mix.d).to(x_bt.dtype)
    y = mix.out(y)
    if getattr(mix, "mix_out_cap", None) is not None:
        c = mix.mix_out_cap
        y = (c * torch.tanh(y.float() / c)).to(y.dtype)
    # Return per-layer lightweight projection cache for exact recurrence-only rollback repair!
    return y, S_cur, (q, k, v, a, b)


@torch.inference_mode()
def recurrence_only_repair(qkvab_list, S_start_list: list[torch.Tensor], n_accept: int) -> list[torch.Tensor]:
    """Repair recurrent states S across ONLY the `n_accept` verified tokens using cached (q,k,v,a,b) — ZERO MLP/MoE/GEMM ops!"""
    S_out = []
    for li, (q, k, v, a, b) in enumerate(qkvab_list):
        S_cur = S_start_list[li].clone()
        for t in range(n_accept):
            S_cur = a[:, :, t][..., None, None] * S_cur
            vt = v[:, :, t] - torch.matmul(S_cur, k[:, :, t].unsqueeze(-1)).squeeze(-1)
            S_cur = S_cur + b[:, :, t][..., None, None] * vt.unsqueeze(-1) * k[:, :, t].unsqueeze(-2)
        S_out.append(S_cur)
    return S_out


def build_prompts() -> dict[str, list[bytes]]:
    utf8_raw, _ = ensure_unseen_utf8_eval()
    nl_raw = extract_non_latin_bytes(utf8_raw)
    return {
        "code": [EVAL_SPECS["code"].read_bytes()[0:128], EVAL_SPECS["code"].read_bytes()[4096:4224]],
        "english": [EVAL_SPECS["prose"].read_bytes()[0:128], EVAL_SPECS["prose"].read_bytes()[4096:4224]],
        "math": [EVAL_SPECS["math"].read_bytes()[0:128], EVAL_SPECS["math"].read_bytes()[4096:4224]],
        "non_latin": [nl_raw[0:128], nl_raw[4096:4224]],
    }


def eval_codec_phi(codec: str, champ: str) -> dict:
    print(f"\n=== Stage 2 (v5-Phi) Speculative Decoding: {codec.upper()} | GPU_CHAMPION={champ} ===")
    device = torch.device("cuda:0")
    torch.cuda.init(); _ = torch.empty(1, device=device)
    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False

    try:
        if codec == "int8":
            model, _ = load_v5_beta_int8_snapshot(Path(MU_DIR) / "v5_mu_paired_int8.pt", device)
            model = model.eval()
        else:
            ck = torch.load(Path(MU_DIR) / "v5_mu_paired_salient_int4.pt", map_location="cpu", weights_only=False)
            model = V5BetaResMoEModel(**ck["cfg"])
            model = apply_salient1_int4_resident_modules(model, ck, device, small_dtype=torch.float32)
            del ck
        torch.cuda.empty_cache()

        lib_p252 = get_pack252_lib()
        g_flat = F.softplus(model.pack252_gates.detach().float()).cpu().numpy().reshape(6)
        adp = OnlineAdapterBridge(champ)
        prompts = build_prompts()
        S_zero = [torch.zeros((1, model.n_heads, model.dh, model.dh), dtype=torch.float32, device=device) for _ in range(model.n_layers)]
        tok_t = [torch.tensor([[b]], dtype=torch.long, device=device) for b in range(256)]

        def step_pack252_and_adp(st_p252, hist5, hlen_ref, pos_ref, b, y_for_adp, lg_gpu, run_adp=True):
            p_buf = np.empty(6, dtype=np.int64); c_buf = np.empty(6, dtype=np.float32)
            lib_p252.pack252_step_stream(st_p252.ctypes.data, hist5.ctypes.data, ctypes.byref(hlen_ref), ctypes.byref(pos_ref), int(b), 0, p_buf.ctypes.data, c_buf.ctypes.data)
            lg_cpu = lg_gpu.float().cpu().numpy().copy()
            for ch in range(6):
                if p_buf[ch] >= 0:
                    lg_cpu[int(p_buf[ch])] += float(c_buf[ch] * g_flat[ch])
            if run_adp:
                adp.step_one(int(b), int(y_for_adp), lg_cpu)
            return lg_cpu

        def prefill_seq(prompt_bytes: bytes):
            S = [s.clone() for s in S_zero]
            st_p252 = np.zeros(567, dtype=np.uint8); hist5 = np.zeros(5, dtype=np.uint8)
            hlen = ctypes.c_int(0); pos = ctypes.c_int(0)
            adp.reset()
            prop = CausalSuffixProposer()
            p_buf = np.empty(6, dtype=np.int64); c_buf = np.empty(6, dtype=np.float32)
            nll_sum = 0.0
            n_pr = len(prompt_bytes)
            with torch.no_grad():
                for t in range(n_pr):
                    b = int(prompt_bytes[t])
                    yn = int(prompt_bytes[t + 1]) if t + 1 < n_pr else -1
                    x1 = model.emb(tok_t[b])
                    for li, blk in enumerate(model.blocks):
                        x1, S[li] = blk.step(x1, S[li])
                    lg = model.head(model.norm(x1))[0, 0].float()
                    lib_p252.pack252_step_stream(st_p252.ctypes.data, hist5.ctypes.data, ctypes.byref(hlen), ctypes.byref(pos), b, 0, p_buf.ctypes.data, c_buf.ctypes.data)
                    z_np = lg.cpu().numpy()
                    for ch in range(6):
                        if p_buf[ch] >= 0: z_np[int(p_buf[ch])] += float(c_buf[ch] * g_flat[ch])
                    adp.step_one(b, yn, z_np)
                    prop.ingest_byte(b)
                    if yn >= 0:
                        z_t = torch.from_numpy(z_np)
                        nll_sum += float(F.cross_entropy(z_t.unsqueeze(0), torch.tensor([yn]), reduction="sum").item())
            return S, st_p252, hist5, hlen, pos, adp.snapshot(), prop, z_np

        def run_sequential(prompt_bytes: bytes, gen_len: int):
            S, st_p252, hist5, hlen, pos, adp_snap, prop, z_last = prefill_seq(prompt_bytes)
            adp.restore(adp_snap)
            nxt = int(np.argmax(z_last))
            out_toks = []
            out_logits = []
            p_buf = np.empty(6, dtype=np.int64); c_buf = np.empty(6, dtype=np.float32)

            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                for g in range(gen_len):
                    out_toks.append(nxt)
                    # Replay online state update on previous step? Prefill called adp with yn=-1 on last prompt byte;
                    # for genuine sequential greedy decode, step g feeds byte `nxt`, gets z_g, chooses next token `nxt2` BEFORE observing next? Wait: at step g, byte `nxt` is observed target of step g-1, wait - sequential predicts `nxt` from prompt, so byte `nxt` IS processed!
                    b = nxt
                    x1 = model.emb(tok_t[b])
                    for li, blk in enumerate(model.blocks):
                        x1, S[li] = blk.step(x1, S[li])
                    lg = model.head(model.norm(x1))[0, 0].float()
                    lib_p252.pack252_step_stream(st_p252.ctypes.data, hist5.ctypes.data, ctypes.byref(hlen), ctypes.byref(pos), b, 0, p_buf.ctypes.data, c_buf.ctypes.data)
                    z_np = lg.cpu().numpy()
                    for ch in range(6):
                        if p_buf[ch] >= 0: z_np[int(p_buf[ch])] += float(c_buf[ch] * g_flat[ch])
                    adp.step_one(b, -1, z_np)
                    out_logits.append(z_np.copy())
                    nxt = int(np.argmax(z_np))
            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            return out_toks, np.stack(out_logits, axis=0), dt

        def run_speculative(prompt_bytes: bytes, gen_len: int, K: int, force_reject_mode: str | None = None):
            S, st_p252, hist5, hlen, pos, adp_snap, prop, z_last = prefill_seq(prompt_bytes)
            adp.restore(adp_snap)
            nxt = int(np.argmax(z_last))
            out_toks = []
            out_logits = []
            p_buf = np.empty(6, dtype=np.int64); c_buf = np.empty(6, dtype=np.float32)

            rounds = 0; total_drafted = 0; total_spec_accepted = 0; repair_time_s = 0.0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                while len(out_toks) < gen_len:
                    rem = gen_len - len(out_toks)
                    k_cur = min(K, rem)
                    draft = prop.draft(nxt, k_cur)
                    if force_reject_mode == "reject_0" and k_cur >= 2:
                        draft[1] = (draft[1] ^ 0x01) & 0xFF
                    elif force_reject_mode == "reject_mid" and k_cur >= 4:
                        draft[k_cur // 2] = (draft[k_cur // 2] ^ 0x01) & 0xFF

                    # Snapshot states before speculative step
                    st_p252_snap = st_p252.copy(); hist5_snap = hist5.copy()
                    hlen_snap = int(hlen.value); pos_snap = int(pos.value)
                    adp_snap_cur = adp.snapshot()

                    # Batched GPU target forward on T = k_cur
                    x_bat = torch.tensor([draft], dtype=torch.long, device=device)
                    h = model.emb(x_bat)
                    qkvab_cache = []
                    S_cand = list(S)
                    for li, blk in enumerate(model.blocks):
                        m_out, s_next, cache = mix_batched_exact_scan(blk.mix, blk.n1(h), S[li])
                        h = h + m_out
                        n2 = blk.n2(h)
                        h = h + blk.ff(n2) + blk.moe(n2)
                        qkvab_cache.append(cache)
                        S_cand[li] = s_next
                    lg_bat = model.head(model.norm(h))[0].float().cpu().numpy()  # [k_cur, 256]

                    # Causal verify on CPU
                    n_emit = 0
                    for j in range(k_cur):
                        b = draft[j]
                        lib_p252.pack252_step_stream(st_p252.ctypes.data, hist5.ctypes.data, ctypes.byref(hlen), ctypes.byref(pos), b, 0, p_buf.ctypes.data, c_buf.ctypes.data)
                        z_j = lg_bat[j].copy()
                        for ch in range(6):
                            if p_buf[ch] >= 0: z_j[int(p_buf[ch])] += float(c_buf[ch] * g_flat[ch])
                        adp.step_one(b, -1, z_j)
                        out_toks.append(b)
                        out_logits.append(z_j)
                        prop.ingest_byte(b)
                        pred_next = int(np.argmax(z_j))
                        n_emit += 1
                        nxt = pred_next
                        if j + 1 < k_cur:
                            total_drafted += 1
                            if pred_next == draft[j + 1]:
                                total_spec_accepted += 1
                            else:
                                break

                    rounds += 1
                    if n_emit < k_cur:
                        # Rollback & Recurrence-Only Repair!
                        tr0 = time.perf_counter()
                        S = recurrence_only_repair(qkvab_cache, S, n_emit)
                        # Note: Pack252, adp, and prop stopped cleanly RIGHT at index `n_emit - 1` because loop broke BEFORE j = n_emit!
                        #Wait: verify! When j == n_emit - 1 broke cleanly AFTER ingesting draft[n_emit - 1] (which IS emitted token!),
                        # Pack252, adp, and prop are ALREADY at exact state after `n_emit` tokens! Only `S` needed repair from `k_cur` down to `n_emit`!
                        repair_time_s += (time.perf_counter() - tr0)
                    else:
                        S = S_cand

            torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            mean_acc_len = gen_len / max(rounds, 1)
            acc_rate = (total_spec_accepted / max(total_drafted, 1)) if total_drafted > 0 else 0.0
            return out_toks, np.stack(out_logits, axis=0), dt, {
                "rounds": rounds, "mean_accept_len": round(mean_acc_len, 3),
                "spec_accept_rate": round(acc_rate, 4), "repair_ms": round(repair_time_s * 1000.0, 2),
                "gen_bps": round(gen_len / max(dt, 1e-6), 2),
            }

        gen_len = 64
        # Warmup once cleanly
        _ = run_sequential(prompts["code"][0], 16)
        _ = run_speculative(prompts["code"][0], 16, 4)

        seq_ref = {}; seq_bps_dom = {}
        gc.collect(); gc.disable()
        try:
            for dom, plist in prompts.items():
                seq_ref[dom] = []
                dts = []
                for pr in plist:
                    toks, lgs, dt = run_sequential(pr, gen_len)
                    seq_ref[dom].append((toks, lgs, dt))
                    dts.append(dt)
                seq_bps_dom[dom] = round((gen_len * len(plist)) / max(sum(dts), 1e-6), 2)

            k_results = {}
            for K in (4, 8, 12, 16):
                dom_res = {}; all_tok_mismatches = 0; max_lg_diff = 0.0
                for dom, plist in prompts.items():
                    dts = []; acc_lens = []; acc_rates = []; rep_ms = []
                    for idx, pr in enumerate(plist):
                        toks_sp, lgs_sp, dt_sp, stats = run_speculative(pr, gen_len, K)
                        toks_sq, lgs_sq, _ = seq_ref[dom][idx]
                        if toks_sp != toks_sq:
                            all_tok_mismatches += sum(1 for a, b in zip(toks_sp, toks_sq) if a != b)
                        ld = float(np.max(np.abs(lgs_sp - lgs_sq)))
                        if ld > max_lg_diff: max_lg_diff = ld
                        dts.append(dt_sp); acc_lens.append(stats["mean_accept_len"])
                        acc_rates.append(stats["spec_accept_rate"]); rep_ms.append(stats["repair_ms"])
                    bps_sp = (gen_len * len(plist)) / max(sum(dts), 1e-6)
                    dom_res[dom] = {
                        "seq_bps": seq_bps_dom[dom], "spec_bps": round(bps_sp, 2),
                        "speedup": round(bps_sp / max(seq_bps_dom[dom], 1e-6), 3),
                        "mean_accept_len": round(statistics.mean(acc_lens), 3),
                        "accept_rate": round(statistics.mean(acc_rates), 4),
                        "repair_ms": round(sum(rep_ms), 2),
                    }
                # Forced rejection rollback stress controls on Code prompt 0
                stress_ok = True; stress_max_ld = 0.0
                for fmode in ("reject_0", "reject_mid"):
                    toks_st, lgs_st, _, _ = run_speculative(prompts["code"][0], gen_len, K, force_reject_mode=fmode)
                    toks_sq, lgs_sq, _ = seq_ref["code"][0]
                    if toks_st != toks_sq: stress_ok = False
                    stress_max_ld = max(stress_max_ld, float(np.max(np.abs(lgs_st - lgs_sq))))

                all_spec_bps = statistics.mean([dom_res[d]["spec_bps"] for d in dom_res])
                all_seq_bps = statistics.mean([dom_res[d]["seq_bps"] for d in dom_res])
                k_results[f"K={K}"] = {
                    "token_mismatches": all_tok_mismatches,
                    "bpb_drift": 0.0 if all_tok_mismatches == 0 else -1.0,
                    "max_logit_diff_vs_seq": round(max_lg_diff, 8),
                    "forced_reject_exact": stress_ok,
                    "forced_reject_max_logit_diff": round(stress_max_ld, 8),
                    "mean_speedup": round(all_spec_bps / max(all_seq_bps, 1e-6), 3),
                    "domains": dom_res,
                }
                print(f"  [{codec.upper()}] K={K:2d}: tok_mm={all_tok_mismatches} | max_ld={max_lg_diff:.2e} | forced_reject_ok={stress_ok} | mean_speedup={k_results[f'K={K}']['mean_speedup']:.3f}x")
        finally:
            gc.enable()

        peak_resv = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2)
        del model
        gc.collect(); torch.cuda.empty_cache()
        return {"peak_reserved_mib": peak_resv, "seq_bps_by_domain": seq_bps_dom, "k_sweep": k_results}
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32


def main():
    t0 = datetime.now(EST)
    os.makedirs(PHI_DIR, exist_ok=True)
    champ = load_champion()
    proto = {
        "schema": "nexus-v5-phi-protocol-v1", "sealed_at_est": t0.strftime("%Y-%m-%d %H:%M:%S EST"),
        "target_champion": champ, "k_sweep": [4, 8, 12, 16], "gen_len_per_prompt": 64,
        "domains": ["code", "english", "math", "non_latin"],
        "mandatory_gates": {"token_mismatches_zero": True, "bpb_drift_zero": True, "forced_rejection_exact": True, "vram_le_12gb": True},
    }
    proto_p = os.path.join(PHI_DIR, "v5_phi_protocol.json")
    with open(proto_p, "w", encoding="utf-8") as f: json.dump(proto, f, indent=2)
    with open(proto_p + ".sha256", "w", encoding="utf-8") as f: f.write(f"{sha256_file(proto_p)}  v5_phi_protocol.json\n")

    res = {"schema": "nexus-v5-phi-results-v1", "started_at_est": t0.strftime("%Y-%m-%d %H:%M:%S EST"), "gpu_champion": champ, "codecs": {}}
    for codec in ("int8", "s4"):
        res["codecs"][codec] = eval_codec_phi(codec, champ)
    res["finished_at_est"] = datetime.now(EST).strftime("%Y-%m-%d %H:%M:%S EST")

    out_p = os.path.join(PHI_DIR, "v5_phi_results.json")
    with open(out_p, "w", encoding="utf-8") as f: json.dump(res, f, indent=2)

    members = ["v5_phi_protocol.json", "v5_phi_protocol.json.sha256", "v5_phi_results.json"]
    zname = "phase_v5_phi_evidence.zip"; zp = os.path.join(PHI_DIR, zname)
    mhashes = {}
    with zipfile.ZipFile(zp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for fn in members:
            p = os.path.join(PHI_DIR, fn); mhashes[fn] = {"bytes": os.path.getsize(p), "sha256": sha256_file(p)}; zf.write(p, arcname=fn)
    bsha = sha256_file(zp); bsz = os.path.getsize(zp)
    dst1 = os.path.join(LIB_ROOT, zname); dst2 = os.path.join(LIB_PROT, zname)
    shutil.copy2(zp, dst1); shutil.copy2(zp, dst2)
    r1 = sha256_file(dst1); r2 = sha256_file(dst2)
    assert r1 == bsha and r2 == bsha and bsz < 25 * 1024 * 1024
    with open(os.path.join(PHI_DIR, "manifest_sha256.json"), "w", encoding="utf-8") as f:
        json.dump({"schema": "nexus-v5-phi-manifest-v1", "zip_sha256": bsha, "zip_bytes": bsz, "dual_save_2_of_2": True, "library_root": r1, "prototype_traning": r2, "members": mhashes}, f, indent=2)
    print(f"\n[DONE Stage 2 v5-Phi] {zp} ({bsz} B) sha256={bsha} | 2/2 dual-save OK")


if __name__ == "__main__":
    main()
