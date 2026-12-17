/* v5_upsilon_online.c - Standalone Zero-Heap Online Test-Time Adaptation (Stage 1: v5-Upsilon)
 *
 * Preserves frozen v5-Tau-C (2,168 B) canonical state 0.0-feedback untouched, adding:
 *   - UpsilonArmA (2,208 B aligned <= 2,208 B):
 *       v5-Tau-C canonical + post-canonical 2 B INT8 ASCII Case/Temp pass (0.0 non-ASCII drift)
 *       + 8 B (4x2xint8, decay 0.990) 2nd-order prev_c4 -> cur_role_2 UTF-8 transition.
 *   - UpsilonArmB (2,240 B aligned <= 2,304 B):
 *       Arm A + component-local self-correcting Fine-8 residual (32 B <= 96 B, 0.0 ASCII drift)
 *       updated strictly from post-addition probabilities p(canon + t2 + Fine-8).
 *
 * Zero heap allocations, zero FP16/VMOVW ops, retention >= 0.990f, -lm strictly last.
 */
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Canonical v5-Tau-C constants (untouched) */
#define UPS_LR_C        0.20f
#define UPS_RETAIN_C    0.999f
#define UPS_CLAMP_C     8.0f
#define UPS_LR_F        0.10f
#define UPS_RETAIN_F    0.9995f
#define UPS_CLAMP_F     4.0f
#define UPS_LR_U        0.05f
#define UPS_RETAIN_U    0.995f
#define UPS_CLAMP_U     2.0f
#define UPS_LR_V        0.075f
#define UPS_RETAIN_V    0.995f
#define UPS_CLAMP_V     2.5f
#define UPS_LR_ASC      0.015f
#define UPS_RETAIN_ASC  0.995f
#define UPS_CLAMP_ASC   1.0f
#define UPS_LR_AV128    0.025f
#define UPS_RETAIN_AV   0.995f
#define UPS_CLAMP_AV    1.0f
#define UPS_LR_T16      0.05f
#define UPS_RETAIN_T16  0.995f
#define UPS_CLAMP_T16   1.5f

/* Post-canonical v5-Upsilon parameters */
#define UPS_SCALE_CASE  (0.16f / 127.0f)
#define UPS_LR_CASE     0.012f
#define UPS_RETAIN_CASE 0.995f

#define UPS_SCALE_TEMP  (0.05f / 127.0f)
#define UPS_LR_TEMP     0.008f
#define UPS_RETAIN_TEMP 0.995f

#define UPS_SCALE_T2    (0.24f / 127.0f)
#define UPS_LR_T2       0.030f
#define UPS_RETAIN_T2   0.990f

#define UPS_LR_F8       0.020f
#define UPS_RETAIN_F8   0.995f
#define UPS_CLAMP_F8    0.50f

static inline float clampf(float x, float lo, float hi) {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

static inline int8_t clamp_i8(long v) {
    if (v < -127L) return (int8_t)-127;
    if (v > 127L) return (int8_t)127;
    return (int8_t)v;
}

static uint8_t G_PERM16[16];
static uint8_t G_PERM128_ASC[128];
static uint8_t G_ASC_CLS[128];
static float   G_CASE_SIGN[128];
static const uint8_t G_PERM4[4] = {2u, 0u, 3u, 1u};
static int G_TABLES_INIT = 0;

static void ensure_ups_tables(void) {
    if (G_TABLES_INIT) return;
    for (int b = 0; b < 128; ++b) {
        if ((b >= 48 && b <= 57) || (b >= 65 && b <= 90) || (b >= 97 && b <= 122)) {
            G_ASC_CLS[b] = 0u;
        } else if ((b >= 33 && b <= 47) || (b >= 58 && b <= 64) || (b >= 91 && b <= 96) || (b >= 123 && b <= 126)) {
            G_ASC_CLS[b] = 1u;
        } else {
            G_ASC_CLS[b] = 2u;
        }
        if (b >= 65 && b <= 90) G_CASE_SIGN[b] = 1.0f;
        else if (b >= 97 && b <= 122) G_CASE_SIGN[b] = -1.0f;
        else G_CASE_SIGN[b] = 0.0f;
        G_PERM128_ASC[b] = (uint8_t)b;
    }
    for (int i = 0; i < 16; ++i) G_PERM16[i] = (uint8_t)i;

    uint32_t rng = 20261218u;
    for (int i = 15; i > 0; --i) {
        rng = rng * 1664525u + 1013904223u;
        int j = (int)((rng >> 16) % (uint32_t)(i + 1));
        uint8_t t = G_PERM16[i]; G_PERM16[i] = G_PERM16[j]; G_PERM16[j] = t;
    }
    rng = 20261217u;
    for (int i = 127; i > 0; --i) {
        rng = rng * 1664525u + 1013904223u;
        int j = (int)((rng >> 16) % (uint32_t)(i + 1));
        uint8_t t = G_PERM128_ASC[i]; G_PERM128_ASC[i] = G_PERM128_ASC[j]; G_PERM128_ASC[j] = t;
    }
    G_TABLES_INIT = 1;
}

typedef struct {
    float coarse[4];
    float fine[8];
    float ufine[16];
    float val[128];
    float a_syn;
    float a_ws;
    float asc_val[128];
    float t16[16][16];
} UpsTauCCanon; /* 2,168 B exact */

typedef char ups_chk_canon[(sizeof(UpsTauCCanon) == 2168) ? 1 : -1];

static inline double logsumexp128_f64(const float *z128) {
    double mx = (double)z128[0];
    for (int k = 1; k < 128; ++k) {
        double v = (double)z128[k];
        if (v > mx) mx = v;
    }
    double s = 0.0;
    for (int k = 0; k < 128; ++k) s += exp((double)z128[k] - mx);
    return mx + log(s);
}

static inline void softmax256_buckets_and_na(const float *logits256, float *p_c, float *p_f, float *p_u, float *p_na128) {
    float mx = logits256[0];
    for (int i = 1; i < 256; ++i) if (logits256[i] > mx) mx = logits256[i];
    float ex[256], den = 0.0f;
    for (int i = 0; i < 256; ++i) { float e = expf(logits256[i] - mx); ex[i] = e; den += e; }
    float inv_den = 1.0f / den;
    for (int k = 0; k < 4; ++k) { float s = 0.0f; int base = 128 + k * 32; for (int i = 0; i < 32; ++i) s += ex[base + i]; p_c[k] = s * inv_den; }
    for (int j = 0; j < 8; ++j) { float s = 0.0f; int base = 128 + j * 16; for (int i = 0; i < 16; ++i) s += ex[base + i]; p_f[j] = s * inv_den; }
    for (int m = 0; m < 16; ++m) { float s = 0.0f; int base = 128 + m * 8; for (int i = 0; i < 8; ++i) s += ex[base + i]; p_u[m] = s * inv_den; }
    for (int k = 0; k < 128; ++k) p_na128[k] = ex[128 + k] * inv_den;
}

static inline void update_rho_a_core(float coarse[4], float fine[8], float ufine[16], const float pc[4], const float pf[8], const float pu[16], int yt) {
    float gc[4]; double nc2 = 0.0;
    for (int k = 0; k < 4; ++k) {
        float ind = (yt >= 128 && ((yt - 128) >> 5) == k) ? 1.0f : 0.0f;
        gc[k] = ind - pc[k]; nc2 += (double)gc[k] * (double)gc[k];
    }
    float facc = fminf(1.0f, 1.0f / fmaxf((float)sqrt(nc2), 1e-20f));
    for (int k = 0; k < 4; ++k) coarse[k] = clampf(UPS_RETAIN_C * coarse[k] + UPS_LR_C * (gc[k] * facc), -UPS_CLAMP_C, UPS_CLAMP_C);

    float gfr[8]; double nf2 = 0.0;
    for (int k = 0; k < 4; ++k) {
        int j0 = 2 * k, j1 = 2 * k + 1;
        float i0 = (yt >= 128 && ((yt - 128) >> 4) == j0) ? 1.0f : 0.0f;
        float i1 = (yt >= 128 && ((yt - 128) >> 4) == j1) ? 1.0f : 0.0f;
        float res = 0.5f * ((i0 - pf[j0]) - (i1 - pf[j1]));
        gfr[j0] = res; gfr[j1] = -res; nf2 += 2.0 * (double)res * (double)res;
    }
    float facf = fminf(1.0f, 1.0f / fmaxf((float)sqrt(nf2), 1e-20f));
    for (int j = 0; j < 8; ++j) fine[j] = clampf(UPS_RETAIN_F * fine[j] + UPS_LR_F * (gfr[j] * facf), -UPS_CLAMP_F, UPS_CLAMP_F);

    for (int m = 0; m < 8; ++m) {
        int u0 = 2 * m, u1 = 2 * m + 1;
        float i0 = (yt >= 128 && ((yt - 128) >> 3) == u0) ? 1.0f : 0.0f;
        float i1 = (yt >= 128 && ((yt - 128) >> 3) == u1) ? 1.0f : 0.0f;
        float gu_res = 0.5f * ((i0 - pu[u0]) - (i1 - pu[u1]));
        ufine[u0] = clampf(UPS_RETAIN_U * ufine[u0] + UPS_LR_U * gu_res, -UPS_CLAMP_U, UPS_CLAMP_U);
        ufine[u1] = clampf(UPS_RETAIN_U * ufine[u1] - UPS_LR_U * gu_res, -UPS_CLAMP_U, UPS_CLAMP_U);
    }
}

static inline void canonical_tau_c_step(UpsTauCCanon *s, int xb, int yt, float *z, int *armed_acc) {
    /* Exact bitwise mirror of v5_tau_online.c tau_armc_step_seq */
    float asyn = s->a_syn, aws = s->a_ws;
    double d_cls[3] = { -(double)asyn - (double)aws, (double)asyn - (double)aws, (double)aws };
    double l0_a = logsumexp128_f64(z);
    double z1a[128], ma = -1e30;
    for (int b = 0; b < 128; ++b) {
        z1a[b] = (double)z[b] + d_cls[G_ASC_CLS[b]] + (double)s->asc_val[b];
        if (z1a[b] > ma) ma = z1a[b];
    }
    double sa = 0.0;
    for (int b = 0; b < 128; ++b) sa += exp(z1a[b] - ma);
    double sha = (ma + log(sa)) - l0_a, inv_sa = 1.0 / sa;
    double w_a[128];
    for (int b = 0; b < 128; ++b) { w_a[b] = exp(z1a[b] - ma) * inv_sa; z[b] = (float)(z1a[b] - sha); }

    if (yt >= 0 && yt < 128) {
        double es = 0.0, ew = 0.0;
        for (int b = 0; b < 128; ++b) {
            double q = w_a[b]; uint8_t c = G_ASC_CLS[b];
            if (c == 1u) es += q; else if (c == 0u) es -= q;
            if (c == 2u) ew += q; else ew -= q;
        }
        uint8_t yc = G_ASC_CLS[yt];
        s->a_syn = clampf(UPS_RETAIN_ASC * asyn + UPS_LR_ASC * (float)(((yc == 1u) ? 1.0 : ((yc == 0u) ? -1.0 : 0.0)) - es), -UPS_CLAMP_ASC, UPS_CLAMP_ASC);
        s->a_ws  = clampf(UPS_RETAIN_ASC * aws  + UPS_LR_ASC * (float)(((yc == 2u) ? 1.0 : -1.0) - ew), -UPS_CLAMP_ASC, UPS_CLAMP_ASC);
        double gv[128], sum_gv = 0.0;
        for (int b = 0; b < 128; ++b) { double g = ((b == yt) ? 1.0 : 0.0) - w_a[b]; gv[b] = g; sum_gv += g; }
        double mean_g = sum_gv * (1.0 / 128.0);
        for (int b = 0; b < 128; ++b) s->asc_val[b] = clampf(UPS_RETAIN_AV * s->asc_val[b] + UPS_LR_AV128 * (float)(gv[b] - mean_g), -UPS_CLAMP_AV, UPS_CLAMP_AV);
    } else if (yt >= 128) {
        s->a_syn = UPS_RETAIN_ASC * asyn; s->a_ws = UPS_RETAIN_ASC * aws;
        for (int b = 0; b < 128; ++b) s->asc_val[b] *= UPS_RETAIN_AV;
    }

    if (xb >= 128) {
        *armed_acc += 1;
        int pb = (xb - 128) >> 3;
        for (int b = 128; b < 256; ++b) z[b] += s->coarse[(b - 128) >> 5] + s->fine[(b - 128) >> 4] + s->ufine[(b - 128) >> 3];
        double l0_na = logsumexp128_f64(z + 128);
        double z1r[128], mr = -1e30;
        for (int k = 0; k < 128; ++k) { z1r[k] = (double)z[128 + k] + (double)s->val[k] + (double)s->t16[pb][k >> 3]; if (z1r[k] > mr) mr = z1r[k]; }
        double sr = 0.0;
        for (int k = 0; k < 128; ++k) sr += exp(z1r[k] - mr);
        double shr = (mr + log(sr)) - l0_na;
        for (int k = 0; k < 128; ++k) z[128 + k] = (float)(z1r[k] - shr);

        if (yt >= 0) {
            float pc[4], pf[8], pu[16], pna[128];
            softmax256_buckets_and_na(z, pc, pf, pu, pna);
            update_rho_a_core(s->coarse, s->fine, s->ufine, pc, pf, pu, yt);
            if (yt >= 128) {
                double sum_pna = 0.0; for (int k = 0; k < 128; ++k) sum_pna += (double)pna[k];
                double inv_sp = (sum_pna > 1e-20) ? (1.0 / sum_pna) : 0.0;
                int yk = yt - 128, cur_u = yk >> 3;
                double gv[128], sum_gv = 0.0;
                for (int k = 0; k < 128; ++k) { double g = ((k == yk) ? 1.0 : 0.0) - (double)pna[k] * inv_sp; gv[k] = g; sum_gv += g; }
                double mg = sum_gv * (1.0 / 128.0);
                for (int k = 0; k < 128; ++k) s->val[k] = clampf(UPS_RETAIN_V * s->val[k] + UPS_LR_V * (float)(gv[k] - mg), -UPS_CLAMP_V, UPS_CLAMP_V);
                double gt[16], sum_gt = 0.0;
                for (int u = 0; u < 16; ++u) {
                    double qu = 0.0; int base = u * 8;
                    for (int i = 0; i < 8; ++i) qu += (double)pna[base + i];
                    double g = ((u == cur_u) ? 1.0 : 0.0) - qu * inv_sp;
                    gt[u] = g; sum_gt += g;
                }
                double mt = sum_gt * (1.0 / 16.0);
                for (int u = 0; u < 16; ++u) s->t16[pb][u] = clampf(UPS_RETAIN_T16 * s->t16[pb][u] + UPS_LR_T16 * (float)(gt[u] - mt), -UPS_CLAMP_T16, UPS_CLAMP_T16);
            } else {
                for (int k = 0; k < 128; ++k) s->val[k] *= UPS_RETAIN_V;
                for (int u = 0; u < 16; ++u) s->t16[pb][u] *= UPS_RETAIN_T16;
            }
        }
    } else if (yt >= 0) {
        for (int k = 0; k < 128; ++k) s->val[k] *= UPS_RETAIN_V;
    }
}

/* =========================================================================
 * Arm A (2,208 B aligned) & Arm B (2,240 B aligned)
 * ========================================================================= */
typedef struct {
    UpsTauCCanon canon;     /* 2,168 B exact (0.0 feedback) */
    int8_t  q_case;         /* 1 B INT8 ASCII Case bias */
    int8_t  q_temp;         /* 1 B INT8 ASCII Temperature scale */
    int8_t  t2[4][2];       /* 8 B (4x2xint8) 2nd-order prev_c4 -> cur_role_2 */
    uint8_t prev_b;         /* 1 B */
    uint8_t has_prev;       /* 1 B */
    uint8_t pad[28];        /* -> 2,208 B exact */
} UpsilonArmAState;

typedef struct {
    UpsTauCCanon canon;     /* 2,168 B exact (0.0 feedback) */
    int8_t  q_case;         /* 1 B */
    int8_t  q_temp;         /* 1 B */
    int8_t  t2[4][2];       /* 8 B */
    uint8_t prev_b;         /* 1 B */
    uint8_t has_prev;       /* 1 B */
    uint8_t pad0[4];        /* align float fine8 to 4B boundary -> 2,184 B */
    float   fine8[8];       /* 32 B component-local self-correcting Fine-8 (<= 96 B) */
    uint8_t pad1[24];       /* -> 2,240 B exact <= 2,304 B */
} UpsilonArmBState;

typedef char ups_chk_a[(sizeof(UpsilonArmAState) <= 2208 && (sizeof(UpsilonArmAState) % 8) == 0) ? 1 : -1];
typedef char ups_chk_b[(sizeof(UpsilonArmBState) <= 2304 && (sizeof(UpsilonArmBState) % 8) == 0) ? 1 : -1];

void upsilon_arma_init(UpsilonArmAState *s) { ensure_ups_tables(); memset(s, 0, sizeof(*s)); }
void upsilon_armb_init(UpsilonArmBState *s) { ensure_ups_tables(); memset(s, 0, sizeof(*s)); }

static inline void post_ascii_case_temp(
    float *z_real_out,
    float *z_sham_out,
    int8_t *q_case,
    int8_t *q_temp,
    int yt,
    int sham
) {
    int8_t qc = *q_case, qt = *q_temp;
    if (qc != 0 || qt != 0 || yt >= 0) {
        double c_val = (double)qc * (double)UPS_SCALE_CASE;
        double a_tmp = (double)qt * (double)UPS_SCALE_TEMP;

        double mz = 0.0;
        for (int b = 0; b < 128; ++b) mz += (double)z_real_out[b];
        mz *= (1.0 / 128.0);
        double l0 = logsumexp128_f64(z_real_out);

        double zc_pre[128], zr[128], mr = -1e30;
        for (int b = 0; b < 128; ++b) {
            double c_b = clampf((float)((double)z_real_out[b] - mz), -4.0f, 4.0f);
            zc_pre[b] = c_b;
            zr[b] = (double)z_real_out[b] + c_val * (double)G_CASE_SIGN[b] + a_tmp * c_b;
            if (zr[b] > mr) mr = zr[b];
        }
        double sr = 0.0;
        for (int b = 0; b < 128; ++b) sr += exp(zr[b] - mr);
        double shr = (mr + log(sr)) - l0, inv_sr = 1.0 / sr;

        double zs[128], ms = -1e30;
        if (sham) {
            for (int b = 0; b < 128; ++b) {
                int bs = (int)G_PERM128_ASC[b];
                zs[b] = (double)z_sham_out[b] + c_val * (double)G_CASE_SIGN[bs] + a_tmp * zc_pre[bs];
                if (zs[b] > ms) ms = zs[b];
            }
            double ss = 0.0;
            for (int b = 0; b < 128; ++b) ss += exp(zs[b] - ms);
            double shs = (ms + log(ss)) - l0;
            for (int b = 0; b < 128; ++b) z_sham_out[b] = (float)(zs[b] - shs);
        }

        double w[128];
        for (int b = 0; b < 128; ++b) {
            w[b] = exp(zr[b] - mr) * inv_sr;
            if (!sham) z_real_out[b] = (float)(zr[b] - shr);
            else z_real_out[b] = (float)(zr[b] - shr);
        }

        if (yt >= 0 && yt < 128) {
            double ec = 0.0, et = 0.0;
            for (int b = 0; b < 128; ++b) {
                ec += w[b] * (double)G_CASE_SIGN[b];
                et += w[b] * zc_pre[b];
            }
            double gc = (double)G_CASE_SIGN[yt] - ec;
            double gt = zc_pre[yt] - et;
            *q_case = clamp_i8((long)lround((double)UPS_RETAIN_CASE * (double)qc + (double)(UPS_LR_CASE / UPS_SCALE_CASE) * gc));
            *q_temp = clamp_i8((long)lround((double)UPS_RETAIN_TEMP * (double)qt + (double)(UPS_LR_TEMP / UPS_SCALE_TEMP) * gt));
        } else if (yt >= 128) {
            *q_case = clamp_i8((long)lround((double)UPS_RETAIN_CASE * (double)qc));
            *q_temp = clamp_i8((long)lround((double)UPS_RETAIN_TEMP * (double)qt));
        }
    }
}

static inline void post_na_2nd_and_f8(
    float *z_real_out,
    float *z_sham_out,
    int8_t t2[4][2],
    float *fine8, /* NULL for Arm A */
    int xb,
    int yt,
    uint8_t prev_b,
    uint8_t has_prev,
    int sham
) {
    if (xb < 128) return;
    int t2_active = (has_prev != 0 && prev_b >= 128);
    int pc4 = t2_active ? ((int)(prev_b - 128) >> 5) : 0;
    int pc4_s = (int)G_PERM4[pc4];

    double l0_na = logsumexp128_f64(z_real_out + 128);
    double zr[128], mr = -1e30, zs[128], ms = -1e30;
    for (int k = 0; k < 128; ++k) {
        int r2 = (k >= 64) ? 1 : 0;
        double d_t2 = t2_active ? ((double)t2[pc4][r2] * (double)UPS_SCALE_T2) : 0.0;
        double d_f8 = (fine8 != NULL) ? (double)fine8[k >> 4] : 0.0;
        zr[k] = (double)z_real_out[128 + k] + d_t2 + d_f8;
        if (zr[k] > mr) mr = zr[k];
        if (sham) {
            double ds_t2 = t2_active ? ((double)t2[pc4_s][r2] * (double)UPS_SCALE_T2) : 0.0;
            double ds_f8 = (fine8 != NULL) ? (double)fine8[(int)(G_PERM4[k >> 5]) * 2 + ((k >> 4) & 1)] : 0.0;
            zs[k] = (double)z_sham_out[128 + k] + ds_t2 + ds_f8;
            if (zs[k] > ms) ms = zs[k];
        }
    }
    double sr = 0.0;
    for (int k = 0; k < 128; ++k) sr += exp(zr[k] - mr);
    double shr = (mr + log(sr)) - l0_na, inv_sr = 1.0 / sr;
    for (int k = 0; k < 128; ++k) z_real_out[128 + k] = (float)(zr[k] - shr);

    if (sham) {
        double ss = 0.0;
        for (int k = 0; k < 128; ++k) ss += exp(zs[k] - ms);
        double shs = (ms + log(ss)) - l0_na;
        for (int k = 0; k < 128; ++k) z_sham_out[128 + k] = (float)(zs[k] - shs);
    }

    if (yt >= 0) {
        if (yt >= 128) {
            double pna[128];
            for (int k = 0; k < 128; ++k) pna[k] = exp(zr[k] - mr) * inv_sr;
            int yk = yt - 128;

            if (t2_active) {
                double qr0 = 0.0;
                for (int k = 0; k < 64; ++k) qr0 += pna[k];
                double g0 = ((yk < 64) ? 1.0 : 0.0) - qr0;
                t2[pc4][0] = clamp_i8((long)lround((double)UPS_RETAIN_T2 * (double)t2[pc4][0] + (double)(UPS_LR_T2 / UPS_SCALE_T2) * g0));
                t2[pc4][1] = clamp_i8((long)lround((double)UPS_RETAIN_T2 * (double)t2[pc4][1] - (double)(UPS_LR_T2 / UPS_SCALE_T2) * g0));
            }
            if (fine8 != NULL) {
                double pf8[8];
                for (int j = 0; j < 8; ++j) {
                    double s = 0.0; int base = j * 16;
                    for (int i = 0; i < 16; ++i) s += pna[base + i];
                    pf8[j] = s;
                }
                int jf = yk >> 4;
                for (int c = 0; c < 4; ++c) {
                    int j0 = 2 * c, j1 = 2 * c + 1;
                    double i0 = (jf == j0) ? 1.0 : 0.0, i1 = (jf == j1) ? 1.0 : 0.0;
                    float gf = 0.5f * (float)((i0 - pf8[j0]) - (i1 - pf8[j1]));
                    fine8[j0] = clampf(UPS_RETAIN_F8 * fine8[j0] + UPS_LR_F8 * gf, -UPS_CLAMP_F8, UPS_CLAMP_F8);
                    fine8[j1] = clampf(UPS_RETAIN_F8 * fine8[j1] - UPS_LR_F8 * gf, -UPS_CLAMP_F8, UPS_CLAMP_F8);
                }
            }
        } else {
            if (t2_active) {
                t2[pc4][0] = clamp_i8((long)lround((double)UPS_RETAIN_T2 * (double)t2[pc4][0]));
                t2[pc4][1] = clamp_i8((long)lround((double)UPS_RETAIN_T2 * (double)t2[pc4][1]));
            }
            if (fine8 != NULL) {
                for (int j = 0; j < 8; ++j) fine8[j] *= UPS_RETAIN_F8;
            }
        }
    }
}

static void upsilon_arma_exec(UpsilonArmAState *s, const uint8_t *x, const int32_t *y, float *z, int n, int sham, int *armed_out) {
    ensure_ups_tables();
    int armed = 0;
    for (int t = 0; t < n; ++t) {
        int xb = (int)x[t], yt = (int)y[t];
        float *zt = z + (size_t)t * 256u;
        canonical_tau_c_step(&s->canon, xb, yt, zt, &armed);

        float rz[256];
        if (sham) memcpy(rz, zt, sizeof(rz));
        float *zr = sham ? rz : zt;
        post_ascii_case_temp(zr, zt, &s->q_case, &s->q_temp, yt, sham);
        post_na_2nd_and_f8(zr, zt, s->t2, NULL, xb, yt, s->prev_b, s->has_prev, sham);
        s->prev_b = (uint8_t)xb;
        s->has_prev = 1u;
    }
    if (armed_out) *armed_out = armed;
}

static void upsilon_armb_exec(UpsilonArmBState *s, const uint8_t *x, const int32_t *y, float *z, int n, int sham, int *armed_out) {
    ensure_ups_tables();
    int armed = 0;
    for (int t = 0; t < n; ++t) {
        int xb = (int)x[t], yt = (int)y[t];
        float *zt = z + (size_t)t * 256u;
        canonical_tau_c_step(&s->canon, xb, yt, zt, &armed);

        float rz[256];
        if (sham) memcpy(rz, zt, sizeof(rz));
        float *zr = sham ? rz : zt;
        post_ascii_case_temp(zr, zt, &s->q_case, &s->q_temp, yt, sham);
        post_na_2nd_and_f8(zr, zt, s->t2, s->fine8, xb, yt, s->prev_b, s->has_prev, sham);
        s->prev_b = (uint8_t)xb;
        s->has_prev = 1u;
    }
    if (armed_out) *armed_out = armed;
}

void upsilon_arma_step_seq(UpsilonArmAState *s, const uint8_t *x, const int32_t *y, float *z, int n, int *armed) {
    upsilon_arma_exec(s, x, y, z, n, 0, armed);
}
void upsilon_shama_step_seq(UpsilonArmAState *s, const uint8_t *x, const int32_t *y, float *z, int n, int *armed) {
    upsilon_arma_exec(s, x, y, z, n, 1, armed);
}
void upsilon_armb_step_seq(UpsilonArmBState *s, const uint8_t *x, const int32_t *y, float *z, int n, int *armed) {
    upsilon_armb_exec(s, x, y, z, n, 0, armed);
}
void upsilon_shamb_step_seq(UpsilonArmBState *s, const uint8_t *x, const int32_t *y, float *z, int n, int *armed) {
    upsilon_armb_exec(s, x, y, z, n, 1, armed);
}
