"""Pure Python reference mirror for Stage 1 v5-Upsilon (Arm A & Arm B)."""
from __future__ import annotations

import math
import sys
import numpy as np

TAU_DIR = "/mnt/c/Users/camar/nexus_out/v5_tau"
if TAU_DIR not in sys.path:
    sys.path.insert(0, TAU_DIR)

from v5_tau_inference_patch import (
    G_ASC_CLS, TAU_CLAMP_ASC, TAU_CLAMP_AV, TAU_CLAMP_T16, TAU_CLAMP_V,
    TAU_LR_ASC, TAU_LR_AV128, TAU_LR_T16, TAU_LR_V,
    TAU_RETAIN_ASC, TAU_RETAIN_AV, TAU_RETAIN_T16, TAU_RETAIN_V,
    _clampf32, _softmax256_f32, _update_rho_a_core,
)

UPS_SCALE_CASE = 0.16 / 127.0
UPS_LR_CASE = 0.012
UPS_RETAIN_CASE = 0.995

UPS_SCALE_TEMP = 0.05 / 127.0
UPS_LR_TEMP = 0.008
UPS_RETAIN_TEMP = 0.995

UPS_SCALE_T2 = 0.24 / 127.0
UPS_LR_T2 = 0.030
UPS_RETAIN_T2 = 0.990

UPS_LR_F8 = 0.020
UPS_RETAIN_F8 = 0.995
UPS_CLAMP_F8 = 0.50

G_CASE_SIGN = np.array([1.0 if 65 <= b <= 90 else (-1.0 if 97 <= b <= 122 else 0.0) for b in range(128)], dtype=np.float64)


def _clamp_i8(v: int) -> int:
    return max(-127, min(127, int(v)))


def _lround_c(x: float) -> int:
    return int(math.floor(x + 0.5)) if x >= 0.0 else int(math.ceil(x - 0.5))


def py_upsilon_run(mode: str, x_seq: np.ndarray, y_seq: np.ndarray, logits_seq: np.ndarray):
    out = logits_seq.astype(np.float32).copy()
    coarse = np.zeros(4, dtype=np.float32)
    fine = np.zeros(8, dtype=np.float32)
    ufine = np.zeros(16, dtype=np.float32)
    val = np.zeros(128, dtype=np.float32)
    a_syn = np.float32(0.0); a_ws = np.float32(0.0)
    asc_val = np.zeros(128, dtype=np.float32)
    t16 = np.zeros((16, 16), dtype=np.float32)

    q_case = 0; q_temp = 0
    t2 = np.zeros((4, 2), dtype=np.int8)
    fine8 = np.zeros(8, dtype=np.float32)
    prev_b = 0; has_prev = 0
    use_f8 = (mode == "arm_b")

    for t in range(len(x_seq)):
        xb = int(x_seq[t]); yt = int(y_seq[t])
        z = out[t]

        # Canonical v5-Tau-C step
        asyn, aws = float(a_syn), float(a_ws)
        d_cls = np.array([-asyn - aws, asyn - aws, aws], dtype=np.float64)
        z64a = z[:128].astype(np.float64)
        mx0a = float(np.max(z64a))
        l0a = mx0a + math.log(float(np.sum(np.exp(z64a - mx0a))))
        z1a = z64a + d_cls[G_ASC_CLS] + asc_val.astype(np.float64)
        ma = float(np.max(z1a)); ex1a = np.exp(z1a - ma); sa = float(np.sum(ex1a))
        z[:128] = (z1a - ((ma + math.log(sa)) - l0a)).astype(np.float32)
        wa = ex1a / sa
        if 0 <= yt < 128:
            es = float(np.sum(wa[G_ASC_CLS == 1]) - np.sum(wa[G_ASC_CLS == 0]))
            ew = float(np.sum(wa[G_ASC_CLS == 2]) - np.sum(wa[G_ASC_CLS != 2]))
            yc = int(G_ASC_CLS[yt])
            a_syn = _clampf32(float(TAU_RETAIN_ASC) * asyn + float(TAU_LR_ASC) * ((1.0 if yc == 1 else (-1.0 if yc == 0 else 0.0)) - es), -TAU_CLAMP_ASC, TAU_CLAMP_ASC)
            a_ws = _clampf32(float(TAU_RETAIN_ASC) * aws + float(TAU_LR_ASC) * ((1.0 if yc == 2 else -1.0) - ew), -TAU_CLAMP_ASC, TAU_CLAMP_ASC)
            ind = np.zeros(128, dtype=np.float64); ind[yt] = 1.0
            gv = ind - wa; gv -= float(np.mean(gv))
            for b in range(128):
                asc_val[b] = _clampf32(float(TAU_RETAIN_AV) * float(asc_val[b]) + float(TAU_LR_AV128) * float(gv[b]), -TAU_CLAMP_AV, TAU_CLAMP_AV)
        elif yt >= 128:
            a_syn = np.float32(float(TAU_RETAIN_ASC) * asyn)
            a_ws = np.float32(float(TAU_RETAIN_ASC) * aws)
            asc_val[:] = (asc_val * TAU_RETAIN_AV).astype(np.float32)

        if xb >= 128:
            pb = (xb - 128) >> 3
            for b in range(128, 256):
                z[b] = np.float32(float(z[b]) + float(coarse[(b - 128) >> 5]) + float(fine[(b - 128) >> 4]) + float(ufine[(b - 128) >> 3]))
            zna = z[128:256].astype(np.float64); mx0n = float(np.max(zna))
            l0n = mx0n + math.log(float(np.sum(np.exp(zna - mx0n))))
            z1n = zna + val.astype(np.float64) + t16[pb][np.arange(128) >> 3].astype(np.float64)
            mn = float(np.max(z1n))
            z[128:256] = (z1n - ((mn + math.log(float(np.sum(np.exp(z1n - mn))))) - l0n)).astype(np.float32)
            if yt >= 0:
                pc, pf, pu, pna = _softmax256_f32(z)
                _update_rho_a_core(coarse, fine, ufine, pc, pf, pu, yt)
                if yt >= 128:
                    sum_p = float(np.sum(pna.astype(np.float64)))
                    inv_sp = (1.0 / sum_p) if sum_p > 1e-20 else 0.0
                    yk = yt - 128; cur_u = yk >> 3
                    ind = np.zeros(128, dtype=np.float64); ind[yk] = 1.0
                    gv = ind - pna.astype(np.float64) * inv_sp; gv -= float(np.mean(gv))
                    for k in range(128):
                        val[k] = _clampf32(float(TAU_RETAIN_V) * float(val[k]) + float(TAU_LR_V) * float(gv[k]), -TAU_CLAMP_V, TAU_CLAMP_V)
                    qu = np.array([float(np.sum(pna[u * 8 : u * 8 + 8].astype(np.float64))) * inv_sp for u in range(16)], dtype=np.float64)
                    iu = np.zeros(16, dtype=np.float64); iu[cur_u] = 1.0
                    gt = iu - qu; gt -= float(np.mean(gt))
                    for u in range(16):
                        t16[pb, u] = _clampf32(float(TAU_RETAIN_T16) * float(t16[pb, u]) + float(TAU_LR_T16) * float(gt[u]), -TAU_CLAMP_T16, TAU_CLAMP_T16)
                else:
                    val[:] = (val * TAU_RETAIN_V).astype(np.float32)
                    t16[pb, :] = (t16[pb, :] * TAU_RETAIN_T16).astype(np.float32)
        elif yt >= 0:
            val[:] = (val * TAU_RETAIN_V).astype(np.float32)

        # Post-Canonical ASCII Case/Temp
        if q_case != 0 or q_temp != 0 or yt >= 0:
            c_val = float(q_case) * UPS_SCALE_CASE
            a_tmp = float(q_temp) * UPS_SCALE_TEMP
            za = z[:128].astype(np.float64)
            mz = float(np.mean(za))
            mx0 = float(np.max(za)); l0 = mx0 + math.log(float(np.sum(np.exp(za - mx0))))
            zc_pre = np.array([float(np.float32(max(-4.0, min(4.0, float(za[b] - mz))))) for b in range(128)], dtype=np.float64)
            zr = za + c_val * G_CASE_SIGN + a_tmp * zc_pre
            mr = float(np.max(zr)); exr = np.exp(zr - mr); sr = float(np.sum(exr))
            z[:128] = (zr - ((mr + math.log(sr)) - l0)).astype(np.float32)
            w = exr / sr
            if 0 <= yt < 128:
                ec = float(np.sum(w * G_CASE_SIGN)); et = float(np.sum(w * zc_pre))
                q_case = _clamp_i8(_lround_c(UPS_RETAIN_CASE * float(q_case) + (UPS_LR_CASE / UPS_SCALE_CASE) * (float(G_CASE_SIGN[yt]) - ec)))
                q_temp = _clamp_i8(_lround_c(UPS_RETAIN_TEMP * float(q_temp) + (UPS_LR_TEMP / UPS_SCALE_TEMP) * (zc_pre[yt] - et)))
            elif yt >= 128:
                q_case = _clamp_i8(_lround_c(UPS_RETAIN_CASE * float(q_case)))
                q_temp = _clamp_i8(_lround_c(UPS_RETAIN_TEMP * float(q_temp)))

        # Post-Canonical Non-ASCII 2nd-order + optional Fine8
        if xb >= 128:
            t2_active = (has_prev != 0 and prev_b >= 128)
            pc4 = ((prev_b - 128) >> 5) if t2_active else 0
            zn = z[128:256].astype(np.float64)
            mx0n = float(np.max(zn)); l0n = mx0n + math.log(float(np.sum(np.exp(zn - mx0n))))
            r2_idx = (np.arange(128) >= 64).astype(np.int64)
            d_t2 = (t2[pc4][r2_idx].astype(np.float64) * UPS_SCALE_T2) if t2_active else 0.0
            d_f8 = fine8[np.arange(128) >> 4].astype(np.float64) if use_f8 else 0.0
            zrn = zn + d_t2 + d_f8
            mrn = float(np.max(zrn)); exn = np.exp(zrn - mrn); srn = float(np.sum(exn))
            z[128:256] = (zrn - ((mrn + math.log(srn)) - l0n)).astype(np.float32)
            pna = exn / srn
            if yt >= 128:
                yk = yt - 128
                if t2_active:
                    qr0 = float(np.sum(pna[:64]))
                    g0 = (1.0 if yk < 64 else 0.0) - qr0
                    t2[pc4, 0] = _clamp_i8(_lround_c(UPS_RETAIN_T2 * float(t2[pc4, 0]) + (UPS_LR_T2 / UPS_SCALE_T2) * g0))
                    t2[pc4, 1] = _clamp_i8(_lround_c(UPS_RETAIN_T2 * float(t2[pc4, 1]) - (UPS_LR_T2 / UPS_SCALE_T2) * g0))
                if use_f8:
                    pf8 = np.array([float(np.sum(pna[j * 16 : j * 16 + 16])) for j in range(8)], dtype=np.float64)
                    jf = yk >> 4
                    for c in range(4):
                        j0, j1 = 2 * c, 2 * c + 1
                        i0 = 1.0 if jf == j0 else 0.0; i1 = 1.0 if jf == j1 else 0.0
                        gf = np.float32(0.5 * ((i0 - pf8[j0]) - (i1 - pf8[j1])))
                        fine8[j0] = _clampf32(UPS_RETAIN_F8 * float(fine8[j0]) + UPS_LR_F8 * float(gf), -UPS_CLAMP_F8, UPS_CLAMP_F8)
                        fine8[j1] = _clampf32(UPS_RETAIN_F8 * float(fine8[j1]) - UPS_LR_F8 * float(gf), -UPS_CLAMP_F8, UPS_CLAMP_F8)
            elif 0 <= yt < 128:
                if t2_active:
                    t2[pc4, 0] = _clamp_i8(_lround_c(UPS_RETAIN_T2 * float(t2[pc4, 0])))
                    t2[pc4, 1] = _clamp_i8(_lround_c(UPS_RETAIN_T2 * float(t2[pc4, 1])))
                if use_f8:
                    fine8[:] = (fine8 * UPS_RETAIN_F8).astype(np.float32)

        prev_b = xb & 0xFF; has_prev = 1

    canon_flat = np.concatenate([coarse, fine, ufine, val, np.array([a_syn, a_ws], dtype=np.float32), asc_val, t16.reshape(-1)])
    extra = {"q_case": int(q_case), "q_temp": int(q_temp), "t2": t2.copy(), "fine8": fine8.copy()}
    return out, canon_flat, extra
