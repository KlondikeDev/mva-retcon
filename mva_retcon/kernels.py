"""Turbo-charged Fused Triton FlashAttention-2 kernels for MVA, FoX, Retcon-MVA, and CausalCanon.

Optimizations over v1:
  1. Hardware `tl.math.exp2` with pre-scaled LOG2E (eliminates exp overhead in inner loops).
  2. Split off-diagonal (zero causal mask) vs. diagonal (masked) loops in fwd & bwd (FlashAttention-2 style).
  3. Zero-matmul scalar fast path for DU == 1 (FoX): skips `u` loads and `pq @ u^T` matmul completely.
  4. Full 64x64 tiles + num_stages=2 + TF32 Tensor Cores for bf16 `pq @ u^T` (IEEE fp32 kept when inputs are fp32).
  5. Fused Triton `causal_conv4_residual` (fwd + bwd) directly in (B, T, D) layout: zero transposes or padding copies.
"""
import math
import torch
import triton
import triton.language as tl

LOG2E = 1.4426950408889634


# =============================================================================
# 0. FUSED TRITON CAUSAL DEPTHWISE CONV-4 + RESIDUAL (ZERO TRANSPOSES/PAD!)
# =============================================================================

@triton.jit
def _canon4_fwd_kernel(
    X, W, Y,
    stride_xb, stride_xt, stride_xd,
    stride_wd, stride_wk,
    B, T, D,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_t = offs_t < T
    mask_d = offs_d < D

    w0 = tl.load(W + offs_d * stride_wd + 0 * stride_wk, mask=mask_d, other=0.0).to(tl.float32)
    w1 = tl.load(W + offs_d * stride_wd + 1 * stride_wk, mask=mask_d, other=0.0).to(tl.float32)
    w2 = tl.load(W + offs_d * stride_wd + 2 * stride_wk, mask=mask_d, other=0.0).to(tl.float32)
    w3 = tl.load(W + offs_d * stride_wd + 3 * stride_wk, mask=mask_d, other=0.0).to(tl.float32)

    xb = X + pid_b * stride_xb
    # Kernel order matches PyTorch Conv1d left-padded by 3:
    # out[t] = x[t] + w0*x[t-3] + w1*x[t-2] + w2*x[t-1] + w3*x[t]
    x_t = tl.load(xb + offs_t[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                  mask=mask_t[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
    t1 = offs_t - 1
    x_m1 = tl.load(xb + t1[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                   mask=((t1 >= 0) & mask_t)[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
    t2 = offs_t - 2
    x_m2 = tl.load(xb + t2[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                   mask=((t2 >= 0) & mask_t)[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
    t3 = offs_t - 3
    x_m3 = tl.load(xb + t3[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                   mask=((t3 >= 0) & mask_t)[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

    y = x_t * (1.0 + w3[None, :]) + x_m1 * w2[None, :] + x_m2 * w1[None, :] + x_m3 * w0[None, :]
    tl.store(Y + pid_b * stride_xb + offs_t[:, None] * stride_xt + offs_d[None, :] * stride_xd,
             y.to(Y.dtype.element_ty), mask=mask_t[:, None] & mask_d[None, :])


@triton.jit
def _canon4_bwd_kernel(
    X, W, DY, DX, DW_PART,
    stride_xb, stride_xt, stride_xd,
    stride_wd, stride_wk,
    stride_p_bt, stride_p_d, stride_p_k,
    B, T, D, n_t_blocks,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_t = tl.program_id(0)
    pid_d = tl.program_id(1)
    pid_b = tl.program_id(2)

    offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
    offs_d = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
    mask_t = offs_t < T
    mask_d = offs_d < D

    w0 = tl.load(W + offs_d * stride_wd + 0 * stride_wk, mask=mask_d, other=0.0).to(tl.float32)
    w1 = tl.load(W + offs_d * stride_wd + 1 * stride_wk, mask=mask_d, other=0.0).to(tl.float32)
    w2 = tl.load(W + offs_d * stride_wd + 2 * stride_wk, mask=mask_d, other=0.0).to(tl.float32)
    w3 = tl.load(W + offs_d * stride_wd + 3 * stride_wk, mask=mask_d, other=0.0).to(tl.float32)

    xb = X + pid_b * stride_xb
    dyb = DY + pid_b * stride_xb

    # dx[t] = dy[t]*(1+w3) + dy[t+1]*w2 + dy[t+2]*w1 + dy[t+3]*w0
    dy0 = tl.load(dyb + offs_t[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                  mask=mask_t[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
    tp1 = offs_t + 1
    dy1 = tl.load(dyb + tp1[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                  mask=(tp1 < T)[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
    tp2 = offs_t + 2
    dy2 = tl.load(dyb + tp2[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                  mask=(tp2 < T)[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
    tp3 = offs_t + 3
    dy3 = tl.load(dyb + tp3[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                  mask=(tp3 < T)[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

    dx = dy0 * (1.0 + w3[None, :]) + dy1 * w2[None, :] + dy2 * w1[None, :] + dy3 * w0[None, :]
    tl.store(DX + pid_b * stride_xb + offs_t[:, None] * stride_xt + offs_d[None, :] * stride_xd,
             dx.to(DX.dtype.element_ty), mask=mask_t[:, None] & mask_d[None, :])

    # Partial dW over this (b, pid_t) block: dw[k] = sum_t dy[t] * x[t - (3 - k)]
    x_t = tl.load(xb + offs_t[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                  mask=mask_t[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
    tm1 = offs_t - 1
    x_m1 = tl.load(xb + tm1[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                   mask=((tm1 >= 0) & mask_t)[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
    tm2 = offs_t - 2
    x_m2 = tl.load(xb + tm2[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                   mask=((tm2 >= 0) & mask_t)[:, None] & mask_d[None, :], other=0.0).to(tl.float32)
    tm3 = offs_t - 3
    x_m3 = tl.load(xb + tm3[:, None] * stride_xt + offs_d[None, :] * stride_xd,
                   mask=((tm3 >= 0) & mask_t)[:, None] & mask_d[None, :], other=0.0).to(tl.float32)

    bt_idx = pid_b * n_t_blocks + pid_t
    p_base = DW_PART + bt_idx * stride_p_bt + offs_d * stride_p_d
    tl.store(p_base + 0 * stride_p_k, tl.sum(dy0 * x_m3, axis=0), mask=mask_d)
    tl.store(p_base + 1 * stride_p_k, tl.sum(dy0 * x_m2, axis=0), mask=mask_d)
    tl.store(p_base + 2 * stride_p_k, tl.sum(dy0 * x_m1, axis=0), mask=mask_d)
    tl.store(p_base + 3 * stride_p_k, tl.sum(dy0 * x_t, axis=0), mask=mask_d)


class _Canon4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w):
        # x: (B, T, D), w: (D, 1, 4)
        x = x.contiguous()
        w2 = w.squeeze(1).contiguous()  # (D, 4)
        B, T, D = x.shape
        y = torch.empty_like(x)
        BLOCK_T, BLOCK_D = 64, 64
        grid = (triton.cdiv(T, BLOCK_T), triton.cdiv(D, BLOCK_D), B)
        _canon4_fwd_kernel[grid](
            x, w2, y,
            *x.stride(), *w2.stride(),
            B, T, D,
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        ctx.save_for_backward(x, w2)
        return y

    @staticmethod
    def backward(ctx, dy):
        x, w2 = ctx.saved_tensors
        dy = dy.to(x.dtype).contiguous()
        B, T, D = x.shape
        dx = torch.empty_like(x)
        BLOCK_T, BLOCK_D = 64, 64
        n_t = triton.cdiv(T, BLOCK_T)
        dw_part = torch.empty((B * n_t, D, 4), device=x.device, dtype=torch.float32)
        grid = (n_t, triton.cdiv(D, BLOCK_D), B)
        _canon4_bwd_kernel[grid](
            x, w2, dy, dx, dw_part,
            *x.stride(), *w2.stride(), *dw_part.stride(),
            B, T, D, n_t,
            BLOCK_T=BLOCK_T, BLOCK_D=BLOCK_D,
            num_warps=4,
        )
        dw = dw_part.sum(dim=0).unsqueeze(1).to(w2.dtype)
        return dx, dw


def canon4_residual_triton(x, weight):
    """Fused residual causal depthwise conv-4 in (B, T, D) layout (zero transposes/padding)."""
    return _Canon4Fn.apply(x, weight)


# =============================================================================
# 1. SINGLE-STREAM FUSED MVA / FOX FLASHATTENTION-2 (TURBO FORWARD + BACKWARD)
# =============================================================================

@triton.jit
def _mva_fwd_kernel(
    Q, K, V, PQ, U, BK, Out, L,
    sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_ub, stride_uh, stride_ut, stride_ud,
    stride_bkb, stride_bkh, stride_bkt,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    IS_SCALAR: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < T
    log2e = 1.4426950408889634

    q = tl.load(Q + pid_b * stride_qb + pid_h * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                mask=mask_m[:, None], other=0.0)

    if IS_SCALAR:
        pq_s = tl.load(PQ + pid_b * stride_pqb + pid_h * stride_pqh + offs_m * stride_pqt,
                       mask=mask_m, other=0.0).to(tl.float32) * log2e
    else:
        offs_du = tl.arange(0, DU_PAD)
        mask_du = offs_du < DU
        pq = tl.load(PQ + pid_b * stride_pqb + pid_h * stride_pqh + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                     mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) * log2e

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K + pid_b * stride_kb + pid_h * stride_kh
    v_base = V + pid_b * stride_vb + pid_h * stride_vh
    u_base = U + pid_b * stride_ub + pid_h * stride_uh
    bk_base = BK + pid_b * stride_bkb + pid_h * stride_bkh

    # Split loop: Phase 1 = strictly off-diagonal blocks (NO causal mask needed!), Phase 2 = diagonal block(s)
    diag_start = (pid_m * BLOCK_M // BLOCK_N) * BLOCK_N
    hi = tl.minimum((pid_m + 1) * BLOCK_M, T)

    # Phase 1: Unmasked off-diagonal key tiles
    for start_n in range(0, diag_start, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        v = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd)
        bk = tl.load(bk_base + offs_n * stride_bkt).to(tl.float32) * log2e

        if USE_IEEE:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * sm_scale_log2
        else:
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2

        if IS_SCALAR:
            qk += pq_s[:, None] + bk[None, :]
        else:
            u = tl.load(u_base + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud,
                        mask=mask_du[None, :], other=0.0).to(tl.float32)
            if USE_IEEE:
                qk += tl.dot(pq, tl.trans(u), input_precision="ieee") + bk[None, :]
            else:
                qk += tl.dot(pq, tl.trans(u), input_precision="tf32") + bk[None, :]

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(mask_m, m_ij, 0.0)
        p = tl.math.exp2(qk - m_ij_safe[:, None])
        alpha = tl.where(mask_m, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if USE_IEEE:
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
        m_i = m_ij_safe

    # Phase 2: Causal-masked diagonal tile(s)
    for start_n in range(diag_start, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
        bk = tl.load(bk_base + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e

        if USE_IEEE:
            qk = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * sm_scale_log2
        else:
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2

        if IS_SCALAR:
            qk += pq_s[:, None] + bk[None, :]
        else:
            u = tl.load(u_base + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud,
                        mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
            if USE_IEEE:
                qk += tl.dot(pq, tl.trans(u), input_precision="ieee") + bk[None, :]
            else:
                qk += tl.dot(pq, tl.trans(u), input_precision="tf32") + bk[None, :]

        valid = (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
        qk = tl.where(valid, qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(mask_m, m_ij, 0.0)
        p = tl.where(valid, tl.math.exp2(qk - m_ij_safe[:, None]), 0.0)
        alpha = tl.where(mask_m, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if USE_IEEE:
            acc = acc * alpha[:, None] + tl.dot(p, v, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
        m_i = m_ij_safe

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = (acc / l_safe[:, None]).to(Out.dtype.element_ty)
    tl.store(Out + pid_b * stride_ob + pid_h * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od,
             out, mask=mask_m[:, None])
    # Store LSE in base-2 so backward uses hardware exp2 directly!
    lse2 = m_i + tl.math.log2(l_safe)
    tl.store(L + pid_b * stride_lb + pid_h * stride_lh + offs_m * stride_lt, lse2, mask=mask_m)


@triton.jit
def _mva_bwd_dkdv_kernel(
    Q, K, V, PQ, U, BK, DO, L2, Delta,
    DK, DV, DU_OUT, DBK,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_ub, stride_uh, stride_ut, stride_ud,
    stride_bkb, stride_bkh, stride_bkt,
    stride_dob, stride_doh, stride_dot, stride_dod,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    IS_SCALAR: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_n = offs_n < T
    log2e = 1.4426950408889634

    k = tl.load(K + pid_b * stride_kb + pid_h * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd,
                mask=mask_n[:, None], other=0.0)
    v = tl.load(V + pid_b * stride_vb + pid_h * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd,
                mask=mask_n[:, None], other=0.0)
    bk2 = tl.load(BK + pid_b * stride_bkb + pid_h * stride_bkh + offs_n * stride_bkt,
                  mask=mask_n, other=0.0).to(tl.float32) * log2e

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dbk = tl.zeros([BLOCK_N], dtype=tl.float32)
    if not IS_SCALAR:
        offs_du = tl.arange(0, DU_PAD)
        mask_du = offs_du < DU
        u = tl.load(U + pid_b * stride_ub + pid_h * stride_uh + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud,
                    mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        du = tl.zeros([BLOCK_N, DU_PAD], dtype=tl.float32)

    q_base = Q + pid_b * stride_qb + pid_h * stride_qh
    pq_base = PQ + pid_b * stride_pqb + pid_h * stride_pqh
    do_base = DO + pid_b * stride_dob + pid_h * stride_doh
    l_base = L2 + pid_b * stride_lb + pid_h * stride_lh
    d_base = Delta + pid_b * stride_lb + pid_h * stride_lh

    lo_m = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
    diag_end = tl.minimum(T, ((pid_n + 1) * BLOCK_N + BLOCK_M - 1) // BLOCK_M * BLOCK_M)

    # Phase 1: Diagonal masked query block(s)
    for start_m in range(lo_m, diag_end, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q = tl.load(q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_base + offs_m[:, None] * stride_dot + offs_d[None, :] * stride_dod, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(l_base + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(d_base + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        if USE_IEEE:
            qk2 = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * sm_scale_log2
        else:
            qk2 = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2

        if IS_SCALAR:
            pq_s = tl.load(pq_base + offs_m * stride_pqt, mask=mask_m, other=0.0).to(tl.float32)
            qk2 += pq_s[:, None] * log2e + bk2[None, :]
        else:
            pq = tl.load(pq_base + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                         mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
            if USE_IEEE:
                qk2 += tl.dot(pq, tl.trans(u), input_precision="ieee") * log2e + bk2[None, :]
            else:
                qk2 += tl.dot(pq, tl.trans(u), input_precision="tf32") * log2e + bk2[None, :]

        valid = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
        p = tl.where(valid, tl.math.exp2(qk2 - lse2[:, None]), 0.0)

        if USE_IEEE:
            dv += tl.dot(tl.trans(p), do, input_precision="ieee")
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        else:
            dv += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
        ds = p * (dp - delta[:, None])

        if USE_IEEE:
            dk += tl.dot(tl.trans(ds), q, input_precision="ieee") * sm_scale
        else:
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32) * sm_scale
        dbk += tl.sum(ds, axis=0)
        if not IS_SCALAR:
            if USE_IEEE:
                du += tl.dot(tl.trans(ds), pq, input_precision="ieee")
            else:
                du += tl.dot(tl.trans(ds), pq, input_precision="tf32")

    # Phase 2: Strictly off-diagonal query blocks (NO causal mask!)
    for start_m in range(diag_end, T, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q = tl.load(q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_base + offs_m[:, None] * stride_dot + offs_d[None, :] * stride_dod, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(l_base + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(d_base + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        if USE_IEEE:
            qk2 = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * sm_scale_log2
        else:
            qk2 = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2

        if IS_SCALAR:
            pq_s = tl.load(pq_base + offs_m * stride_pqt, mask=mask_m, other=0.0).to(tl.float32)
            qk2 += pq_s[:, None] * log2e + bk2[None, :]
        else:
            pq = tl.load(pq_base + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                         mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
            if USE_IEEE:
                qk2 += tl.dot(pq, tl.trans(u), input_precision="ieee") * log2e + bk2[None, :]
            else:
                qk2 += tl.dot(pq, tl.trans(u), input_precision="tf32") * log2e + bk2[None, :]

        p = tl.where(mask_m[:, None] & mask_n[None, :], tl.math.exp2(qk2 - lse2[:, None]), 0.0)

        if USE_IEEE:
            dv += tl.dot(tl.trans(p), do, input_precision="ieee")
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
        else:
            dv += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
        ds = p * (dp - delta[:, None])

        if USE_IEEE:
            dk += tl.dot(tl.trans(ds), q, input_precision="ieee") * sm_scale
        else:
            dk += tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32) * sm_scale
        dbk += tl.sum(ds, axis=0)
        if not IS_SCALAR:
            if USE_IEEE:
                du += tl.dot(tl.trans(ds), pq, input_precision="ieee")
            else:
                du += tl.dot(tl.trans(ds), pq, input_precision="tf32")

    tl.store(DK + pid_b * stride_kb + pid_h * stride_kh + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd,
             dk.to(DK.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DV + pid_b * stride_vb + pid_h * stride_vh + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd,
             dv.to(DV.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DBK + pid_b * stride_bkb + pid_h * stride_bkh + offs_n * stride_bkt, dbk, mask=mask_n)
    if not IS_SCALAR:
        tl.store(DU_OUT + pid_b * stride_ub + pid_h * stride_uh + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud,
                 du, mask=mask_n[:, None] & mask_du[None, :])


@triton.jit
def _mva_bwd_dq_kernel(
    Q, K, V, PQ, U, BK, DO, L2, Delta,
    DQ, DPQ,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_ub, stride_uh, stride_ut, stride_ud,
    stride_bkb, stride_bkh, stride_bkt,
    stride_dob, stride_doh, stride_dot, stride_dod,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    IS_SCALAR: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < T
    log2e = 1.4426950408889634

    q = tl.load(Q + pid_b * stride_qb + pid_h * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                mask=mask_m[:, None], other=0.0)
    do = tl.load(DO + pid_b * stride_dob + pid_h * stride_doh + offs_m[:, None] * stride_dot + offs_d[None, :] * stride_dod,
                 mask=mask_m[:, None], other=0.0)
    lse2 = tl.load(L2 + pid_b * stride_lb + pid_h * stride_lh + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
    delta = tl.load(Delta + pid_b * stride_lb + pid_h * stride_lh + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    if IS_SCALAR:
        pq_s = tl.load(PQ + pid_b * stride_pqb + pid_h * stride_pqh + offs_m * stride_pqt,
                       mask=mask_m, other=0.0).to(tl.float32) * log2e
        dpq_s = tl.zeros([BLOCK_M], dtype=tl.float32)
    else:
        offs_du = tl.arange(0, DU_PAD)
        mask_du = offs_du < DU
        pq = tl.load(PQ + pid_b * stride_pqb + pid_h * stride_pqh + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                     mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) * log2e
        dpq = tl.zeros([BLOCK_M, DU_PAD], dtype=tl.float32)

    k_base = K + pid_b * stride_kb + pid_h * stride_kh
    v_base = V + pid_b * stride_vb + pid_h * stride_vh
    u_base = U + pid_b * stride_ub + pid_h * stride_uh
    bk_base = BK + pid_b * stride_bkb + pid_h * stride_bkh

    diag_start = (pid_m * BLOCK_M // BLOCK_N) * BLOCK_N
    hi = tl.minimum((pid_m + 1) * BLOCK_M, T)

    # Phase 1: Unmasked off-diagonal key tiles
    for start_n in range(0, diag_start, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        v = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd)
        bk2 = tl.load(bk_base + offs_n * stride_bkt).to(tl.float32) * log2e

        if USE_IEEE:
            qk2 = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * sm_scale_log2
        else:
            qk2 = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2

        if IS_SCALAR:
            qk2 += pq_s[:, None] + bk2[None, :]
        else:
            u = tl.load(u_base + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud,
                        mask=mask_du[None, :], other=0.0).to(tl.float32)
            if USE_IEEE:
                qk2 += tl.dot(pq, tl.trans(u), input_precision="ieee") + bk2[None, :]
            else:
                qk2 += tl.dot(pq, tl.trans(u), input_precision="tf32") + bk2[None, :]

        p = tl.where(mask_m[:, None], tl.math.exp2(qk2 - lse2[:, None]), 0.0)
        if USE_IEEE:
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds, k, input_precision="ieee") * sm_scale
        else:
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k).to(tl.float32) * sm_scale

        if IS_SCALAR:
            dpq_s += tl.sum(ds, axis=1)
        else:
            if USE_IEEE:
                dpq += tl.dot(ds, u, input_precision="ieee")
            else:
                dpq += tl.dot(ds, u, input_precision="tf32")

    # Phase 2: Causal-masked diagonal tile(s)
    for start_n in range(diag_start, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
        bk2 = tl.load(bk_base + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e

        if USE_IEEE:
            qk2 = tl.dot(q, tl.trans(k), input_precision="ieee").to(tl.float32) * sm_scale_log2
        else:
            qk2 = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale_log2

        if IS_SCALAR:
            qk2 += pq_s[:, None] + bk2[None, :]
        else:
            u = tl.load(u_base + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud,
                        mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
            if USE_IEEE:
                qk2 += tl.dot(pq, tl.trans(u), input_precision="ieee") + bk2[None, :]
            else:
                qk2 += tl.dot(pq, tl.trans(u), input_precision="tf32") + bk2[None, :]

        valid = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
        p = tl.where(valid, tl.math.exp2(qk2 - lse2[:, None]), 0.0)
        if USE_IEEE:
            dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds, k, input_precision="ieee") * sm_scale
        else:
            dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(k.dtype), k).to(tl.float32) * sm_scale

        if IS_SCALAR:
            dpq_s += tl.sum(ds, axis=1)
        else:
            if USE_IEEE:
                dpq += tl.dot(ds, u, input_precision="ieee")
            else:
                dpq += tl.dot(ds, u, input_precision="tf32")

    tl.store(DQ + pid_b * stride_qb + pid_h * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
             dq.to(DQ.dtype.element_ty), mask=mask_m[:, None])
    if IS_SCALAR:
        tl.store(DPQ + pid_b * stride_pqb + pid_h * stride_pqh + offs_m * stride_pqt, dpq_s, mask=mask_m)
    else:
        tl.store(DPQ + pid_b * stride_pqb + pid_h * stride_pqh + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                 dpq, mask=mask_m[:, None] & mask_du[None, :])


class _MVAFlashAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pq, u, bk, is_scalar=False):
        q = q.contiguous()
        k = k.to(q.dtype).contiguous()
        v = v.to(q.dtype).contiguous()
        pq = pq.float().contiguous()
        u = u.float().contiguous()
        bk = bk.float().contiguous()

        B, H, T, D = q.shape
        DU = pq.shape[-1]
        DU_PAD = max(16, triton.next_power_of_2(DU))
        use_ieee = (q.dtype == torch.float32)
        sm_scale = 1.0 / math.sqrt(D)
        sm_scale_log2 = sm_scale * LOG2E

        out = torch.empty_like(q)
        L2 = torch.empty((B, H, T), device=q.device, dtype=torch.float32)

        BLOCK_M = 64
        BLOCK_N = 64 if not use_ieee else 32
        num_stages = 2 if not use_ieee else 1
        grid = (triton.cdiv(T, BLOCK_M), B * H)
        _mva_fwd_kernel[grid](
            q, k, v, pq, u, bk, out, L2,
            sm_scale_log2,
            *q.stride(), *k.stride(), *v.stride(),
            *pq.stride(), *u.stride(), *bk.stride(),
            *out.stride(), *L2.stride(),
            B, H, T,
            HEAD_DIM=D, DU=DU, DU_PAD=DU_PAD,
            IS_SCALAR=is_scalar, USE_IEEE=use_ieee,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=num_stages,
        )
        ctx.save_for_backward(q, k, v, pq, u, bk, out, L2)
        ctx.sm_scale = sm_scale
        ctx.sm_scale_log2 = sm_scale_log2
        ctx.DU = DU
        ctx.DU_PAD = DU_PAD
        ctx.is_scalar = is_scalar
        ctx.use_ieee = use_ieee
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, pq, u, bk, out, L2 = ctx.saved_tensors
        do = do.to(q.dtype).contiguous()
        B, H, T, D = q.shape
        delta = (do.float() * out.float()).sum(dim=-1).contiguous()

        dq = torch.empty_like(q)
        dk = torch.empty_like(k)
        dv = torch.empty_like(v)
        dpq = torch.empty_like(pq)
        du = torch.zeros_like(u) if ctx.is_scalar else torch.empty_like(u)
        dbk = torch.empty_like(bk)

        if ctx.use_ieee:
            BM_K, BN_K, BM_Q, BN_Q, stg = 32, 32, 32, 32, 1
        elif ctx.is_scalar:
            BM_K, BN_K, BM_Q, BN_Q, stg = 64, 64, 64, 64, 2
        else:
            # DU=8 keeps (pq, u, du/dpq) in registers: 32x64 / 64x32 avoids register spilling on sm_86
            BM_K, BN_K, BM_Q, BN_Q, stg = 32, 64, 64, 32, 1
        grid_n = (triton.cdiv(T, BN_K), B * H)
        _mva_bwd_dkdv_kernel[grid_n](
            q, k, v, pq, u, bk, do, L2, delta,
            dk, dv, du, dbk,
            ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *k.stride(), *v.stride(),
            *pq.stride(), *u.stride(), *bk.stride(),
            *do.stride(), *L2.stride(),
            B, H, T,
            HEAD_DIM=D, DU=ctx.DU, DU_PAD=ctx.DU_PAD,
            IS_SCALAR=ctx.is_scalar, USE_IEEE=ctx.use_ieee,
            BLOCK_M=BM_K, BLOCK_N=BN_K,
            num_warps=4, num_stages=stg,
        )
        grid_m = (triton.cdiv(T, BM_Q), B * H)
        _mva_bwd_dq_kernel[grid_m](
            q, k, v, pq, u, bk, do, L2, delta,
            dq, dpq,
            ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *k.stride(), *v.stride(),
            *pq.stride(), *u.stride(), *bk.stride(),
            *do.stride(), *L2.stride(),
            B, H, T,
            HEAD_DIM=D, DU=ctx.DU, DU_PAD=ctx.DU_PAD,
            IS_SCALAR=ctx.is_scalar, USE_IEEE=ctx.use_ieee,
            BLOCK_M=BM_Q, BLOCK_N=BN_Q,
            num_warps=4, num_stages=stg,
        )
        return dq, dk, dv, dpq, (None if ctx.is_scalar else du), dbk, None


def mva_flash_attn(q, k, v, pq, u, bk):
    """Fused Triton FlashAttention-2 for MVA (O(T) memory).
    Uses v4 shift-anchored bf16 Tensor Cores + hoisted scales for bf16/fp16 (DU > 1),
    zero-matmul scalar path for DU == 1, and IEEE fp32 exact path for fp32.
    """
    if q.dtype != torch.float32 and pq.shape[-1] > 1:
        return _MVAv4Fn.apply(q, k, v, pq, u, bk)
    return _MVAFlashAttnFn.apply(q, k, v, pq, u, bk, False)


def fox_flash_attn(q, k, v, P):
    """Zero-matmul fused Triton FlashAttention-2 for 1-D scalar FoX (P_i - P_j)."""
    pq = P.unsqueeze(-1)
    u = pq  # unused in IS_SCALAR=True path
    return _MVAFlashAttnFn.apply(q, k, v, pq, u, -P, True)


# =============================================================================
# 2. DUAL-STREAM RETCON-MVA FUSED FLASHATTENTION-2 (TURBO FORWARD + BACKWARD)
# =============================================================================

@triton.jit
def _retcon_mva_fwd_kernel(
    Q, KR, VR, KL, VL, PQ, UR, BKR, UL, BKL, Out, L2,
    sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_bkb, stride_bkh, stride_bkt,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    CHUNK_C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_du = tl.arange(0, DU_PAD)
    mask_m = offs_m < T
    mask_du = offs_du < DU
    q_cid = offs_m // CHUNK_C
    q_cid_min = (pid_m * BLOCK_M) // CHUNK_C
    log2e = 1.4426950408889634

    q = tl.load(Q + pid_b * stride_qb + pid_h * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
                mask=mask_m[:, None], other=0.0)
    pq = tl.load(PQ + pid_b * stride_pqb + pid_h * stride_pqh + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                 mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) * log2e

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    hi = tl.minimum((pid_m + 1) * BLOCK_M, T)
    kb = pid_b * stride_kb + pid_h * stride_kh
    pqb = pid_b * stride_pqb + pid_h * stride_pqh
    bkb = pid_b * stride_bkb + pid_h * stride_bkh

    pure_ret_end = tl.maximum(0, (q_cid_min - 1) * CHUNK_C)
    pure_ret_blocks_end = (pure_ret_end // BLOCK_N) * BLOCK_N

    # Phase A: Pure settled `ret` tiles (zero masking, single-stream FlashAttention speed!)
    for start_n in range(0, pure_ret_blocks_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        ur = tl.load(UR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                     mask=mask_du[None, :], other=0.0).to(tl.float32)
        bkr = tl.load(BKR + bkb + offs_n * stride_bkt).to(tl.float32) * log2e

        if USE_IEEE:
            qk = tl.dot(q, tl.trans(kr), input_precision="ieee").to(tl.float32) * sm_scale_log2
            qk += tl.dot(pq, tl.trans(ur), input_precision="ieee") + bkr[None, :]
        else:
            qk = tl.dot(q, tl.trans(kr)).to(tl.float32) * sm_scale_log2
            qk += tl.dot(pq, tl.trans(ur), input_precision="tf32") + bkr[None, :]

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(mask_m, m_ij, 0.0)
        p = tl.math.exp2(qk - m_ij_safe[:, None])
        alpha = tl.where(mask_m, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if USE_IEEE:
            acc = acc * alpha[:, None] + tl.dot(p, vr, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(vr.dtype), vr).to(tl.float32)
        m_i = m_ij_safe

    # Phase B: Boundary / diagonal tiles
    for start_n in range(pure_ret_blocks_end, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k_cid = offs_n // CHUNK_C

        is_ret = (k_cid[None, :] <= (q_cid[:, None] - 2)) & mask_n[None, :]
        is_live = (k_cid[None, :] >= (q_cid[:, None] - 1)) & (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
        valid = is_ret | is_live

        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        ur = tl.load(UR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                     mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        bkr = tl.load(BKR + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e

        kl = tl.load(KL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vl = tl.load(VL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        ul = tl.load(UL + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                     mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        bkl = tl.load(BKL + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e

        if USE_IEEE:
            qk_r = tl.dot(q, tl.trans(kr), input_precision="ieee").to(tl.float32) * sm_scale_log2 + tl.dot(pq, tl.trans(ur), input_precision="ieee") + bkr[None, :]
            qk_l = tl.dot(q, tl.trans(kl), input_precision="ieee").to(tl.float32) * sm_scale_log2 + tl.dot(pq, tl.trans(ul), input_precision="ieee") + bkl[None, :]
        else:
            qk_r = tl.dot(q, tl.trans(kr)).to(tl.float32) * sm_scale_log2 + tl.dot(pq, tl.trans(ur), input_precision="tf32") + bkr[None, :]
            qk_l = tl.dot(q, tl.trans(kl)).to(tl.float32) * sm_scale_log2 + tl.dot(pq, tl.trans(ul), input_precision="tf32") + bkl[None, :]
        qk = tl.where(is_ret, qk_r, tl.where(is_live, qk_l, float("-inf")))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(mask_m, m_ij, 0.0)
        p = tl.where(valid, tl.math.exp2(qk - m_ij_safe[:, None]), 0.0)
        p_r = tl.where(is_ret, p, 0.0)
        p_l = tl.where(is_live, p, 0.0)

        alpha = tl.where(mask_m, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if USE_IEEE:
            acc = acc * alpha[:, None] + tl.dot(p_r, vr, input_precision="ieee") + tl.dot(p_l, vl, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p_r.to(vr.dtype), vr).to(tl.float32) + tl.dot(p_l.to(vl.dtype), vl).to(tl.float32)
        m_i = m_ij_safe

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    out = (acc / l_safe[:, None]).to(Out.dtype.element_ty)
    tl.store(Out + pid_b * stride_qb + pid_h * stride_qh + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd,
             out, mask=mask_m[:, None])
    tl.store(L2 + pid_b * stride_lb + pid_h * stride_lh + offs_m * stride_lt, m_i + tl.math.log2(l_safe), mask=mask_m)


@triton.jit
def _retcon_mva_bwd_dkdv_kernel(
    Q, KR, VR, KL, VL, PQ, UR, BKR, UL, BKL, DO, L2, Delta,
    DKR, DVR, DKL, DVL, DUR, DBKR, DUL, DBKL,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_bkb, stride_bkh, stride_bkt,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    CHUNK_C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_du = tl.arange(0, DU_PAD)
    mask_n = offs_n < T
    mask_du = offs_du < DU
    k_cid = offs_n // CHUNK_C
    k_cid_max = tl.minimum(pid_n * BLOCK_N + BLOCK_N - 1, T - 1) // CHUNK_C
    log2e = 1.4426950408889634

    kb = pid_b * stride_kb + pid_h * stride_kh
    pqb = pid_b * stride_pqb + pid_h * stride_pqh
    bkb = pid_b * stride_bkb + pid_h * stride_bkh

    kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
    vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
    ur = tl.load(UR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                 mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
    bkr2 = tl.load(BKR + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e

    kl = tl.load(KL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
    vl = tl.load(VL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
    ul = tl.load(UL + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                 mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
    bkl2 = tl.load(BKL + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e

    dkr = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dvr = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dur = tl.zeros([BLOCK_N, DU_PAD], dtype=tl.float32)
    dbkr = tl.zeros([BLOCK_N], dtype=tl.float32)

    dkl = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dvl = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dul = tl.zeros([BLOCK_N, DU_PAD], dtype=tl.float32)
    dbkl = tl.zeros([BLOCK_N], dtype=tl.float32)

    qb = pid_b * stride_qb + pid_h * stride_qh
    lb = pid_b * stride_lb + pid_h * stride_lh

    lo_m = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
    pure_ret_m = tl.minimum(T, ((k_cid_max + 2) * CHUNK_C + BLOCK_M - 1) // BLOCK_M * BLOCK_M)
    pure_ret_m = tl.maximum(lo_m, pure_ret_m)

    # Phase A: Boundary query blocks
    for start_m in range(lo_m, pure_ret_m, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q_cid = offs_m // CHUNK_C

        is_ret = (k_cid[None, :] <= (q_cid[:, None] - 2)) & mask_m[:, None] & mask_n[None, :]
        is_live = (k_cid[None, :] >= (q_cid[:, None] - 1)) & (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]

        q = tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        pq = tl.load(PQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                     mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        do = tl.load(DO + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(L2 + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(Delta + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        if USE_IEEE:
            qk_r = tl.dot(q, tl.trans(kr), input_precision="ieee").to(tl.float32) * sm_scale_log2 + tl.dot(pq, tl.trans(ur), input_precision="ieee") * log2e + bkr2[None, :]
            qk_l = tl.dot(q, tl.trans(kl), input_precision="ieee").to(tl.float32) * sm_scale_log2 + tl.dot(pq, tl.trans(ul), input_precision="ieee") * log2e + bkl2[None, :]
        else:
            qk_r = tl.dot(q, tl.trans(kr)).to(tl.float32) * sm_scale_log2 + tl.dot(pq, tl.trans(ur), input_precision="tf32") * log2e + bkr2[None, :]
            qk_l = tl.dot(q, tl.trans(kl)).to(tl.float32) * sm_scale_log2 + tl.dot(pq, tl.trans(ul), input_precision="tf32") * log2e + bkl2[None, :]
        p_r = tl.where(is_ret, tl.math.exp2(qk_r - lse2[:, None]), 0.0)
        p_l = tl.where(is_live, tl.math.exp2(qk_l - lse2[:, None]), 0.0)

        if USE_IEEE:
            dvr += tl.dot(tl.trans(p_r), do, input_precision="ieee")
            dvl += tl.dot(tl.trans(p_l), do, input_precision="ieee")
            dp_r = tl.dot(do, tl.trans(vr), input_precision="ieee")
            dp_l = tl.dot(do, tl.trans(vl), input_precision="ieee")
        else:
            dvr += tl.dot(tl.trans(p_r.to(do.dtype)), do).to(tl.float32)
            dvl += tl.dot(tl.trans(p_l.to(do.dtype)), do).to(tl.float32)
            dp_r = tl.dot(do, tl.trans(vr)).to(tl.float32)
            dp_l = tl.dot(do, tl.trans(vl)).to(tl.float32)
        ds_r = p_r * (dp_r - delta[:, None])
        ds_l = p_l * (dp_l - delta[:, None])

        if USE_IEEE:
            dkr += tl.dot(tl.trans(ds_r), q, input_precision="ieee") * sm_scale
            dur += tl.dot(tl.trans(ds_r), pq, input_precision="ieee")
            dkl += tl.dot(tl.trans(ds_l), q, input_precision="ieee") * sm_scale
            dul += tl.dot(tl.trans(ds_l), pq, input_precision="ieee")
        else:
            dkr += tl.dot(tl.trans(ds_r.to(q.dtype)), q).to(tl.float32) * sm_scale
            dur += tl.dot(tl.trans(ds_r), pq, input_precision="tf32")
            dkl += tl.dot(tl.trans(ds_l.to(q.dtype)), q).to(tl.float32) * sm_scale
            dul += tl.dot(tl.trans(ds_l), pq, input_precision="tf32")
        dbkr += tl.sum(ds_r, axis=0)
        dbkl += tl.sum(ds_l, axis=0)

    # Phase B: Pure settled `ret` query blocks
    for start_m in range(pure_ret_m, T, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q = tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        pq = tl.load(PQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                     mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        do = tl.load(DO + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(L2 + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(Delta + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        if USE_IEEE:
            qk_r = tl.dot(q, tl.trans(kr), input_precision="ieee").to(tl.float32) * sm_scale_log2 + tl.dot(pq, tl.trans(ur), input_precision="ieee") * log2e + bkr2[None, :]
        else:
            qk_r = tl.dot(q, tl.trans(kr)).to(tl.float32) * sm_scale_log2 + tl.dot(pq, tl.trans(ur), input_precision="tf32") * log2e + bkr2[None, :]
        p_r = tl.where(mask_m[:, None] & mask_n[None, :], tl.math.exp2(qk_r - lse2[:, None]), 0.0)

        if USE_IEEE:
            dvr += tl.dot(tl.trans(p_r), do, input_precision="ieee")
            dp_r = tl.dot(do, tl.trans(vr), input_precision="ieee")
            ds_r = p_r * (dp_r - delta[:, None])
            dkr += tl.dot(tl.trans(ds_r), q, input_precision="ieee") * sm_scale
            dur += tl.dot(tl.trans(ds_r), pq, input_precision="ieee")
        else:
            dvr += tl.dot(tl.trans(p_r.to(do.dtype)), do).to(tl.float32)
            dp_r = tl.dot(do, tl.trans(vr)).to(tl.float32)
            ds_r = p_r * (dp_r - delta[:, None])
            dkr += tl.dot(tl.trans(ds_r.to(q.dtype)), q).to(tl.float32) * sm_scale
            dur += tl.dot(tl.trans(ds_r), pq, input_precision="tf32")
        dbkr += tl.sum(ds_r, axis=0)

    tl.store(DKR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dkr.to(DKR.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DVR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dvr.to(DVR.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DUR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd, dur, mask=mask_n[:, None] & mask_du[None, :])
    tl.store(DBKR + bkb + offs_n * stride_bkt, dbkr, mask=mask_n)

    tl.store(DKL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dkl.to(DKL.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DVL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dvl.to(DVL.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DUL + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd, dul, mask=mask_n[:, None] & mask_du[None, :])
    tl.store(DBKL + bkb + offs_n * stride_bkt, dbkl, mask=mask_n)


@triton.jit
def _retcon_mva_bwd_dq_kernel(
    Q, KR, VR, KL, VL, PQ, UR, BKR, UL, BKL, DO, L2, Delta,
    DQ, DPQ,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_bkb, stride_bkh, stride_bkt,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    CHUNK_C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_du = tl.arange(0, DU_PAD)
    mask_m = offs_m < T
    mask_du = offs_du < DU
    q_cid = offs_m // CHUNK_C
    q_cid_min = (pid_m * BLOCK_M) // CHUNK_C
    log2e = 1.4426950408889634

    qb = pid_b * stride_qb + pid_h * stride_qh
    kb = pid_b * stride_kb + pid_h * stride_kh
    pqb = pid_b * stride_pqb + pid_h * stride_pqh
    bkb = pid_b * stride_bkb + pid_h * stride_bkh
    lb = pid_b * stride_lb + pid_h * stride_lh

    q = tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
    pq2 = tl.load(PQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                  mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) * log2e
    do = tl.load(DO + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
    lse2 = tl.load(L2 + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
    delta = tl.load(Delta + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    dpq = tl.zeros([BLOCK_M, DU_PAD], dtype=tl.float32)

    hi = tl.minimum((pid_m + 1) * BLOCK_M, T)
    pure_ret_end = tl.maximum(0, (q_cid_min - 1) * CHUNK_C)
    pure_ret_blocks_end = (pure_ret_end // BLOCK_N) * BLOCK_N

    # Phase A: Pure settled `ret` key tiles
    for start_n in range(0, pure_ret_blocks_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        ur = tl.load(UR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                     mask=mask_du[None, :], other=0.0).to(tl.float32)
        bkr2 = tl.load(BKR + bkb + offs_n * stride_bkt).to(tl.float32) * log2e

        if USE_IEEE:
            qk = tl.dot(q, tl.trans(kr), input_precision="ieee").to(tl.float32) * sm_scale_log2 + tl.dot(pq2, tl.trans(ur), input_precision="ieee") + bkr2[None, :]
        else:
            qk = tl.dot(q, tl.trans(kr)).to(tl.float32) * sm_scale_log2 + tl.dot(pq2, tl.trans(ur), input_precision="tf32") + bkr2[None, :]
        p = tl.where(mask_m[:, None], tl.math.exp2(qk - lse2[:, None]), 0.0)
        if USE_IEEE:
            dp = tl.dot(do, tl.trans(vr), input_precision="ieee")
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds, kr, input_precision="ieee") * sm_scale
            dpq += tl.dot(ds, ur, input_precision="ieee")
        else:
            dp = tl.dot(do, tl.trans(vr)).to(tl.float32)
            ds = p * (dp - delta[:, None])
            dq += tl.dot(ds.to(kr.dtype), kr).to(tl.float32) * sm_scale
            dpq += tl.dot(ds, ur, input_precision="tf32")

    # Phase B: Boundary / diagonal tiles
    for start_n in range(pure_ret_blocks_end, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k_cid = offs_n // CHUNK_C

        is_ret = (k_cid[None, :] <= (q_cid[:, None] - 2)) & mask_m[:, None] & mask_n[None, :]
        is_live = (k_cid[None, :] >= (q_cid[:, None] - 1)) & (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]

        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        ur = tl.load(UR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                     mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        bkr2 = tl.load(BKR + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e

        kl = tl.load(KL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vl = tl.load(VL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        ul = tl.load(UL + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                     mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        bkl2 = tl.load(BKL + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e

        if USE_IEEE:
            qk_r = tl.dot(q, tl.trans(kr), input_precision="ieee").to(tl.float32) * sm_scale_log2 + tl.dot(pq2, tl.trans(ur), input_precision="ieee") + bkr2[None, :]
            qk_l = tl.dot(q, tl.trans(kl), input_precision="ieee").to(tl.float32) * sm_scale_log2 + tl.dot(pq2, tl.trans(ul), input_precision="ieee") + bkl2[None, :]
        else:
            qk_r = tl.dot(q, tl.trans(kr)).to(tl.float32) * sm_scale_log2 + tl.dot(pq2, tl.trans(ur), input_precision="tf32") + bkr2[None, :]
            qk_l = tl.dot(q, tl.trans(kl)).to(tl.float32) * sm_scale_log2 + tl.dot(pq2, tl.trans(ul), input_precision="tf32") + bkl2[None, :]
        p_r = tl.where(is_ret, tl.math.exp2(qk_r - lse2[:, None]), 0.0)
        p_l = tl.where(is_live, tl.math.exp2(qk_l - lse2[:, None]), 0.0)

        if USE_IEEE:
            dp_r = tl.dot(do, tl.trans(vr), input_precision="ieee")
            dp_l = tl.dot(do, tl.trans(vl), input_precision="ieee")
            ds_r = p_r * (dp_r - delta[:, None])
            ds_l = p_l * (dp_l - delta[:, None])
            dq += (tl.dot(ds_r, kr, input_precision="ieee") + tl.dot(ds_l, kl, input_precision="ieee")) * sm_scale
            dpq += tl.dot(ds_r, ur, input_precision="ieee") + tl.dot(ds_l, ul, input_precision="ieee")
        else:
            dp_r = tl.dot(do, tl.trans(vr)).to(tl.float32)
            dp_l = tl.dot(do, tl.trans(vl)).to(tl.float32)
            ds_r = p_r * (dp_r - delta[:, None])
            ds_l = p_l * (dp_l - delta[:, None])
            dq += (tl.dot(ds_r.to(kr.dtype), kr).to(tl.float32) + tl.dot(ds_l.to(kl.dtype), kl).to(tl.float32)) * sm_scale
            dpq += tl.dot(ds_r, ur, input_precision="tf32") + tl.dot(ds_l, ul, input_precision="tf32")

    tl.store(DQ + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, dq.to(DQ.dtype.element_ty), mask=mask_m[:, None])
    tl.store(DPQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd, dpq, mask=mask_m[:, None] & mask_du[None, :])


class _RetconMVAFlashAttnFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, chunk_c):
        q = q.contiguous()
        kr = kr.to(q.dtype).contiguous(); vr = vr.to(q.dtype).contiguous()
        kl = kl.to(q.dtype).contiguous(); vl = vl.to(q.dtype).contiguous()
        pq = pq.float().contiguous()
        ur = ur.float().contiguous(); bkr = bkr.float().contiguous()
        ul = ul.float().contiguous(); bkl = bkl.float().contiguous()

        B, H, T, D = q.shape
        DU = pq.shape[-1]
        DU_PAD = max(16, triton.next_power_of_2(DU))
        use_ieee = (q.dtype == torch.float32)
        sm_scale = 1.0 / math.sqrt(D)
        sm_scale_log2 = sm_scale * LOG2E

        out = torch.empty_like(q)
        L2 = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
        BLOCK_M = 64 if not use_ieee else 32
        BLOCK_N = 32
        grid = (triton.cdiv(T, BLOCK_M), B * H)
        _retcon_mva_fwd_kernel[grid](
            q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, out, L2,
            sm_scale_log2,
            *q.stride(), *kr.stride(), *pq.stride(), *bkr.stride(), *L2.stride(),
            B, H, T,
            CHUNK_C=chunk_c, HEAD_DIM=D, DU=DU, DU_PAD=DU_PAD,
            USE_IEEE=use_ieee,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=1,
        )
        ctx.save_for_backward(q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, out, L2)
        ctx.sm_scale = sm_scale
        ctx.sm_scale_log2 = sm_scale_log2
        ctx.DU = DU
        ctx.DU_PAD = DU_PAD
        ctx.chunk_c = chunk_c
        ctx.use_ieee = use_ieee
        return out

    @staticmethod
    def backward(ctx, do):
        q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, out, L2 = ctx.saved_tensors
        do = do.to(q.dtype).contiguous()
        B, H, T, D = q.shape
        delta = (do.float() * out.float()).sum(dim=-1).contiguous()

        dq = torch.empty_like(q); dpq = torch.empty_like(pq)
        dkr = torch.empty_like(kr); dvr = torch.empty_like(vr)
        dkl = torch.empty_like(kl); dvl = torch.empty_like(vl)
        dur = torch.empty_like(ur); dbkr = torch.empty_like(bkr)
        dul = torch.empty_like(ul); dbkl = torch.empty_like(bkl)

        BLOCK_M = 32
        BLOCK_N = 32
        grid_n = (triton.cdiv(T, BLOCK_N), B * H)
        _retcon_mva_bwd_dkdv_kernel[grid_n](
            q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, do, L2, delta,
            dkr, dvr, dkl, dvl, dur, dbkr, dul, dbkl,
            ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *kr.stride(), *pq.stride(), *bkr.stride(), *L2.stride(),
            B, H, T,
            CHUNK_C=ctx.chunk_c, HEAD_DIM=D, DU=ctx.DU, DU_PAD=ctx.DU_PAD,
            USE_IEEE=ctx.use_ieee,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=1,
        )
        grid_m = (triton.cdiv(T, BLOCK_M), B * H)
        _retcon_mva_bwd_dq_kernel[grid_m](
            q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, do, L2, delta,
            dq, dpq,
            ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *kr.stride(), *pq.stride(), *bkr.stride(), *L2.stride(),
            B, H, T,
            CHUNK_C=ctx.chunk_c, HEAD_DIM=D, DU=ctx.DU, DU_PAD=ctx.DU_PAD,
            USE_IEEE=ctx.use_ieee,
            BLOCK_M=BLOCK_M, BLOCK_N=BLOCK_N,
            num_warps=4, num_stages=1,
        )
        return dq, dkr, dvr, dkl, dvl, dpq, dur, dbkr, dul, dbkl, None


def retcon_mva_flash_attn(q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, chunk_c):
    """Fused Triton FlashAttention-2 for Dual-Stream Retcon-MVA (zero 2T concat, O(T) VRAM).
    Uses v4 register-split (pure 64x64 ret + O(T) local live) + shift-anchored bf16 TC for bf16/fp16,
    and IEEE fp32 exact path for fp32.
    """
    if q.dtype != torch.float32:
        return _RetconMVAv4Fn.apply(q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, chunk_c)
    return _RetconMVAFlashAttnFn.apply(q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, chunk_c)


# =============================================================================
# 3. v4 ELITE-SPEED BF16 TENSOR CORE MVA (HOISTED SCALES + SHIFT-ANCHORED!)
# =============================================================================

@triton.jit
def _mva_v4_fwd_kernel(
    Q, K, V, PQ, U, BK, Out, L2,
    sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_ub, stride_uh, stride_ut, stride_ud,
    stride_bkb, stride_bkh, stride_bkt,
    stride_ob, stride_oh, stride_ot, stride_od,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_du = tl.arange(0, DU_PAD)
    mask_m = offs_m < T
    mask_du = offs_du < DU
    log2e = 1.4426950408889634

    qb = pid_b * stride_qb + pid_h * stride_qh
    pqb = pid_b * stride_pqb + pid_h * stride_pqh
    q = (tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0).to(tl.float32) * sm_scale_log2).to(Q.dtype.element_ty)
    pq_fp32 = tl.load(PQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                      mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) * log2e
    ref_m = tl.minimum(pid_m * BLOCK_M + (BLOCK_M // 2), T - 1)
    p_ref = tl.load(PQ + pqb + ref_m * stride_pqt + offs_du * stride_pqd, mask=mask_du, other=0.0).to(tl.float32) * log2e
    pq_rel = (pq_fp32 - p_ref[None, :]).to(q.dtype)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    k_base = K + pid_b * stride_kb + pid_h * stride_kh
    v_base = V + pid_b * stride_vb + pid_h * stride_vh
    u_base = U + pid_b * stride_ub + pid_h * stride_uh
    bk_base = BK + pid_b * stride_bkb + pid_h * stride_bkh

    diag_start = (pid_m * BLOCK_M // BLOCK_N) * BLOCK_N
    hi = tl.minimum((pid_m + 1) * BLOCK_M, T)

    for start_n in range(0, diag_start, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        v = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd)
        u_fp32 = tl.load(u_base + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud,
                         mask=mask_du[None, :], other=0.0).to(tl.float32)
        bk_eff = tl.load(bk_base + offs_n * stride_bkt).to(tl.float32) * log2e + tl.sum(u_fp32 * p_ref[None, :], axis=1)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32) + tl.dot(pq_rel, tl.trans(u_fp32.to(q.dtype))).to(tl.float32) + bk_eff[None, :]
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(mask_m, m_ij, 0.0)
        p = tl.math.exp2(qk - m_ij_safe[:, None])
        alpha = tl.where(mask_m, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
        m_i = m_ij_safe

    for start_n in range(diag_start, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
        u_fp32 = tl.load(u_base + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud,
                         mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        bk_eff = tl.load(bk_base + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e + tl.sum(u_fp32 * p_ref[None, :], axis=1)

        qk = tl.dot(q, tl.trans(k)).to(tl.float32) + tl.dot(pq_rel, tl.trans(u_fp32.to(q.dtype))).to(tl.float32) + bk_eff[None, :]
        valid = (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
        qk = tl.where(valid, qk, float("-inf"))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(mask_m, m_ij, 0.0)
        p = tl.where(valid, tl.math.exp2(qk - m_ij_safe[:, None]), 0.0)
        alpha = tl.where(mask_m, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v).to(tl.float32)
        m_i = m_ij_safe

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    tl.store(Out + pid_b * stride_ob + pid_h * stride_oh + offs_m[:, None] * stride_ot + offs_d[None, :] * stride_od,
             (acc / l_safe[:, None]).to(Out.dtype.element_ty), mask=mask_m[:, None])
    tl.store(L2 + pid_b * stride_lb + pid_h * stride_lh + offs_m * stride_lt, m_i + tl.math.log2(l_safe), mask=mask_m)


@triton.jit
def _mva_v4_bwd_dkdv_kernel(
    Q, K, V, PQ, U, BK, DO, L2, Delta,
    DK, DV, DU_OUT, DBK,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_ub, stride_uh, stride_ut, stride_ud,
    stride_bkb, stride_bkh, stride_bkt,
    stride_dob, stride_doh, stride_dot, stride_dod,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_du = tl.arange(0, DU_PAD)
    mask_n = offs_n < T
    mask_du = offs_du < DU
    log2e = 1.4426950408889634

    kb = pid_b * stride_kb + pid_h * stride_kh
    vb = pid_b * stride_vb + pid_h * stride_vh
    ub = pid_b * stride_ub + pid_h * stride_uh
    bkb = pid_b * stride_bkb + pid_h * stride_bkh
    pqb = pid_b * stride_pqb + pid_h * stride_pqh

    k_scaled = (tl.load(K + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0).to(tl.float32) * sm_scale_log2).to(K.dtype.element_ty)
    v = tl.load(V + vb + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
    u_fp32 = tl.load(U + ub + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud,
                     mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
    u_log2 = (u_fp32 * log2e).to(k_scaled.dtype)
    bk2 = tl.load(BK + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e

    dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    du = tl.zeros([BLOCK_N, DU_PAD], dtype=tl.float32)
    dbk = tl.zeros([BLOCK_N], dtype=tl.float32)

    q_base = Q + pid_b * stride_qb + pid_h * stride_qh
    pq_base = PQ + pqb
    do_base = DO + pid_b * stride_dob + pid_h * stride_doh
    l_base = L2 + pid_b * stride_lb + pid_h * stride_lh
    d_base = Delta + pid_b * stride_lb + pid_h * stride_lh

    lo_m = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
    diag_end = tl.minimum(T, ((pid_n + 1) * BLOCK_N + BLOCK_M - 1) // BLOCK_M * BLOCK_M)

    for start_m in range(lo_m, diag_end, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q = tl.load(q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_base + offs_m[:, None] * stride_dot + offs_d[None, :] * stride_dod, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(l_base + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(d_base + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        ref_m = tl.minimum(start_m + (BLOCK_M // 2), T - 1)
        p_ref_m = tl.load(pq_base + ref_m * stride_pqt + offs_du * stride_pqd, mask=mask_du, other=0.0).to(tl.float32)
        pq_rel = (tl.load(pq_base + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                          mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) - p_ref_m[None, :]).to(q.dtype)
        bk_eff = bk2 + tl.sum(u_fp32 * (p_ref_m * log2e)[None, :], axis=1)

        qk2 = tl.dot(q, tl.trans(k_scaled)).to(tl.float32) + tl.dot(pq_rel, tl.trans(u_log2)).to(tl.float32) + bk_eff[None, :]
        valid = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
        p = tl.where(valid, tl.math.exp2(qk2 - lse2[:, None]), 0.0)

        dv += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
        ds = p * (tl.dot(do, tl.trans(v)).to(tl.float32) - delta[:, None])
        ds_bf16 = ds.to(q.dtype)
        dbk_m = tl.sum(ds, axis=0)

        dk += tl.dot(tl.trans(ds_bf16), q).to(tl.float32)
        du += tl.dot(tl.trans(ds_bf16), pq_rel).to(tl.float32) + dbk_m[:, None] * p_ref_m[None, :]
        dbk += dbk_m

    for start_m in range(diag_end, T, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q = tl.load(q_base + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(do_base + offs_m[:, None] * stride_dot + offs_d[None, :] * stride_dod, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(l_base + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(d_base + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        ref_m = tl.minimum(start_m + (BLOCK_M // 2), T - 1)
        p_ref_m = tl.load(pq_base + ref_m * stride_pqt + offs_du * stride_pqd, mask=mask_du, other=0.0).to(tl.float32)
        pq_rel = (tl.load(pq_base + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                          mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) - p_ref_m[None, :]).to(q.dtype)
        bk_eff = bk2 + tl.sum(u_fp32 * (p_ref_m * log2e)[None, :], axis=1)

        qk2 = tl.dot(q, tl.trans(k_scaled)).to(tl.float32) + tl.dot(pq_rel, tl.trans(u_log2)).to(tl.float32) + bk_eff[None, :]
        p = tl.where(mask_m[:, None] & mask_n[None, :], tl.math.exp2(qk2 - lse2[:, None]), 0.0)

        dv += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
        ds = p * (tl.dot(do, tl.trans(v)).to(tl.float32) - delta[:, None])
        ds_bf16 = ds.to(q.dtype)
        dbk_m = tl.sum(ds, axis=0)

        dk += tl.dot(tl.trans(ds_bf16), q).to(tl.float32)
        du += tl.dot(tl.trans(ds_bf16), pq_rel).to(tl.float32) + dbk_m[:, None] * p_ref_m[None, :]
        dbk += dbk_m

    dk *= sm_scale
    tl.store(DK + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dk.to(DK.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DV + vb + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, dv.to(DV.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DU_OUT + ub + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud, du, mask=mask_n[:, None] & mask_du[None, :])
    tl.store(DBK + bkb + offs_n * stride_bkt, dbk, mask=mask_n)


@triton.jit
def _mva_v4_bwd_dq_kernel(
    Q, K, V, PQ, U, BK, DO, L2, Delta,
    DQ, DPQ,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_vb, stride_vh, stride_vt, stride_vd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_ub, stride_uh, stride_ut, stride_ud,
    stride_bkb, stride_bkh, stride_bkt,
    stride_dob, stride_doh, stride_dot, stride_dod,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_du = tl.arange(0, DU_PAD)
    mask_m = offs_m < T
    mask_du = offs_du < DU
    log2e = 1.4426950408889634

    qb = pid_b * stride_qb + pid_h * stride_qh
    pqb = pid_b * stride_pqb + pid_h * stride_pqh
    q_scaled = (tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0).to(tl.float32) * sm_scale_log2).to(Q.dtype.element_ty)
    do = tl.load(DO + pid_b * stride_dob + pid_h * stride_doh + offs_m[:, None] * stride_dot + offs_d[None, :] * stride_dod,
                 mask=mask_m[:, None], other=0.0)
    lse2 = tl.load(L2 + pid_b * stride_lb + pid_h * stride_lh + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
    delta = tl.load(Delta + pid_b * stride_lb + pid_h * stride_lh + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

    pq_fp32 = tl.load(PQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                      mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) * log2e
    ref_m = tl.minimum(pid_m * BLOCK_M + (BLOCK_M // 2), T - 1)
    p_ref = tl.load(PQ + pqb + ref_m * stride_pqt + offs_du * stride_pqd, mask=mask_du, other=0.0).to(tl.float32) * log2e
    pq_rel = (pq_fp32 - p_ref[None, :]).to(q_scaled.dtype)

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    dpq = tl.zeros([BLOCK_M, DU_PAD], dtype=tl.float32)

    k_base = K + pid_b * stride_kb + pid_h * stride_kh
    v_base = V + pid_b * stride_vb + pid_h * stride_vh
    u_base = U + pid_b * stride_ub + pid_h * stride_uh
    bk_base = BK + pid_b * stride_bkb + pid_h * stride_bkh

    diag_start = (pid_m * BLOCK_M // BLOCK_N) * BLOCK_N
    hi = tl.minimum((pid_m + 1) * BLOCK_M, T)

    for start_n in range(0, diag_start, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        k = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        v = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd)
        u_fp32 = tl.load(u_base + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud,
                         mask=mask_du[None, :], other=0.0).to(tl.float32)
        u_bf16 = u_fp32.to(q_scaled.dtype)
        bk_eff = tl.load(bk_base + offs_n * stride_bkt).to(tl.float32) * log2e + tl.sum(u_fp32 * p_ref[None, :], axis=1)

        qk2 = tl.dot(q_scaled, tl.trans(k)).to(tl.float32) + tl.dot(pq_rel, tl.trans(u_bf16)).to(tl.float32) + bk_eff[None, :]
        p = tl.where(mask_m[:, None], tl.math.exp2(qk2 - lse2[:, None]), 0.0)
        ds_bf16 = (p * (tl.dot(do, tl.trans(v)).to(tl.float32) - delta[:, None])).to(q_scaled.dtype)

        dq += tl.dot(ds_bf16, k).to(tl.float32)
        dpq += tl.dot(ds_bf16, u_bf16).to(tl.float32)

    for start_n in range(diag_start, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k = tl.load(k_base + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        v = tl.load(v_base + offs_n[:, None] * stride_vt + offs_d[None, :] * stride_vd, mask=mask_n[:, None], other=0.0)
        u_fp32 = tl.load(u_base + offs_n[:, None] * stride_ut + offs_du[None, :] * stride_ud,
                         mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        u_bf16 = u_fp32.to(q_scaled.dtype)
        bk_eff = tl.load(bk_base + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e + tl.sum(u_fp32 * p_ref[None, :], axis=1)

        qk2 = tl.dot(q_scaled, tl.trans(k)).to(tl.float32) + tl.dot(pq_rel, tl.trans(u_bf16)).to(tl.float32) + bk_eff[None, :]
        valid = (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]
        p = tl.where(valid, tl.math.exp2(qk2 - lse2[:, None]), 0.0)
        ds_bf16 = (p * (tl.dot(do, tl.trans(v)).to(tl.float32) - delta[:, None])).to(q_scaled.dtype)

        dq += tl.dot(ds_bf16, k).to(tl.float32)
        dpq += tl.dot(ds_bf16, u_bf16).to(tl.float32)

    dq *= sm_scale
    tl.store(DQ + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, dq.to(DQ.dtype.element_ty), mask=mask_m[:, None])
    tl.store(DPQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd, dpq, mask=mask_m[:, None] & mask_du[None, :])


class _MVAv4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, pq, u, bk):
        q = q.contiguous(); k = k.to(q.dtype).contiguous(); v = v.to(q.dtype).contiguous()
        pq = pq.float().contiguous(); u = u.float().contiguous(); bk = bk.float().contiguous()
        B, H, T, D = q.shape
        DU = pq.shape[-1]
        DU_PAD = max(16, triton.next_power_of_2(DU))
        sm_scale = 1.0 / math.sqrt(D)
        sm_scale_log2 = sm_scale * LOG2E
        out = torch.empty_like(q)
        L2 = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
        BM, BN = (128, 32) if T >= 256 else (64, 32)
        _mva_v4_fwd_kernel[(triton.cdiv(T, BM), B * H)](
            q, k, v, pq, u, bk, out, L2, sm_scale_log2,
            *q.stride(), *k.stride(), *v.stride(), *pq.stride(), *u.stride(), *bk.stride(), *out.stride(), *L2.stride(),
            B, H, T, HEAD_DIM=D, DU=DU, DU_PAD=DU_PAD, BLOCK_M=BM, BLOCK_N=BN,
            num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(q, k, v, pq, u, bk, out, L2)
        ctx.sm_scale = sm_scale; ctx.sm_scale_log2 = sm_scale_log2; ctx.DU = DU; ctx.DU_PAD = DU_PAD
        return out

    @staticmethod
    def backward(ctx, do):
        q, k, v, pq, u, bk, out, L2 = ctx.saved_tensors
        do = do.to(q.dtype).contiguous()
        B, H, T, D = q.shape
        delta = (do.float() * out.float()).sum(dim=-1).contiguous()
        dq = torch.empty_like(q); dk = torch.empty_like(k); dv = torch.empty_like(v)
        dpq = torch.empty_like(pq); du = torch.empty_like(u); dbk = torch.empty_like(bk)
        _mva_v4_bwd_dkdv_kernel[(triton.cdiv(T, 64), B * H)](
            q, k, v, pq, u, bk, do, L2, delta, dk, dv, du, dbk,
            ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *k.stride(), *v.stride(), *pq.stride(), *u.stride(), *bk.stride(), *do.stride(), *L2.stride(),
            B, H, T, HEAD_DIM=D, DU=ctx.DU, DU_PAD=ctx.DU_PAD, BLOCK_M=64, BLOCK_N=64,
            num_warps=4, num_stages=2,
        )
        BM_Q, BN_Q, W_Q, S_Q = (128, 32, 8, 2) if T >= 1024 else (64, 32, 4, 1)
        _mva_v4_bwd_dq_kernel[(triton.cdiv(T, BM_Q), B * H)](
            q, k, v, pq, u, bk, do, L2, delta, dq, dpq,
            ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *k.stride(), *v.stride(), *pq.stride(), *u.stride(), *bk.stride(), *do.stride(), *L2.stride(),
            B, H, T, HEAD_DIM=D, DU=ctx.DU, DU_PAD=ctx.DU_PAD, BLOCK_M=BM_Q, BLOCK_N=BN_Q,
            num_warps=W_Q, num_stages=S_Q,
        )
        return dq, dk, dv, dpq, du, dbk


# =============================================================================
# 4. v4 ELITE-SPEED DUAL-STREAM RETCON-MVA (REGISTER-SPLIT + HOISTED + BF16 TC!)
# =============================================================================

@triton.jit
def _retcon_mva_v4_fwd_kernel(
    Q, KR, VR, KL, VL, PQ, UR, BKR, UL, BKL, Out, L2,
    sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_bkb, stride_bkh, stride_bkt,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    CHUNK_C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_du = tl.arange(0, DU_PAD)
    mask_m = offs_m < T
    mask_du = offs_du < DU
    q_cid = offs_m // CHUNK_C
    q_cid_min = (pid_m * BLOCK_M) // CHUNK_C
    log2e = 1.4426950408889634

    qb = pid_b * stride_qb + pid_h * stride_qh
    kb = pid_b * stride_kb + pid_h * stride_kh
    pqb = pid_b * stride_pqb + pid_h * stride_pqh
    bkb = pid_b * stride_bkb + pid_h * stride_bkh

    q = (tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0).to(tl.float32) * sm_scale_log2).to(Q.dtype.element_ty)
    pq_fp32 = tl.load(PQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                      mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) * log2e
    ref_m = tl.minimum(pid_m * BLOCK_M + (BLOCK_M // 2), T - 1)
    p_ref = tl.load(PQ + pqb + ref_m * stride_pqt + offs_du * stride_pqd, mask=mask_du, other=0.0).to(tl.float32) * log2e
    pq_rel = (pq_fp32 - p_ref[None, :]).to(q.dtype)

    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    hi = tl.minimum((pid_m + 1) * BLOCK_M, T)
    pure_ret_end = tl.maximum(0, (q_cid_min - 1) * CHUNK_C)
    pure_ret_blocks_end = (pure_ret_end // BLOCK_N) * BLOCK_N

    for start_n in range(0, pure_ret_blocks_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        ur_fp32 = tl.load(UR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                          mask=mask_du[None, :], other=0.0).to(tl.float32)
        bkr_eff = tl.load(BKR + bkb + offs_n * stride_bkt).to(tl.float32) * log2e + tl.sum(ur_fp32 * p_ref[None, :], axis=1)

        qk = tl.dot(q, tl.trans(kr)).to(tl.float32) + tl.dot(pq_rel, tl.trans(ur_fp32.to(q.dtype))).to(tl.float32) + bkr_eff[None, :]
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(mask_m, m_ij, 0.0)
        p = tl.math.exp2(qk - m_ij_safe[:, None])
        alpha = tl.where(mask_m, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p.to(vr.dtype), vr).to(tl.float32)
        m_i = m_ij_safe

    for start_n in range(pure_ret_blocks_end, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k_cid = offs_n // CHUNK_C
        is_ret = (k_cid[None, :] <= (q_cid[:, None] - 2)) & mask_n[None, :]
        is_live = (k_cid[None, :] >= (q_cid[:, None] - 1)) & (offs_m[:, None] >= offs_n[None, :]) & mask_n[None, :]
        valid = is_ret | is_live

        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        ur_fp32 = tl.load(UR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                          mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        bkr_eff = tl.load(BKR + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e + tl.sum(ur_fp32 * p_ref[None, :], axis=1)
        qk_r = tl.dot(q, tl.trans(kr)).to(tl.float32) + tl.dot(pq_rel, tl.trans(ur_fp32.to(q.dtype))).to(tl.float32) + bkr_eff[None, :]

        kl = tl.load(KL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vl = tl.load(VL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        ul_fp32 = tl.load(UL + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                          mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        bkl_eff = tl.load(BKL + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e + tl.sum(ul_fp32 * p_ref[None, :], axis=1)
        qk_l = tl.dot(q, tl.trans(kl)).to(tl.float32) + tl.dot(pq_rel, tl.trans(ul_fp32.to(q.dtype))).to(tl.float32) + bkl_eff[None, :]

        qk = tl.where(is_ret, qk_r, tl.where(is_live, qk_l, float("-inf")))
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(mask_m, m_ij, 0.0)
        p = tl.where(valid, tl.math.exp2(qk - m_ij_safe[:, None]), 0.0)
        p_r = tl.where(is_ret, p, 0.0)
        p_l = tl.where(is_live, p, 0.0)

        alpha = tl.where(mask_m, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        acc = acc * alpha[:, None] + tl.dot(p_r.to(vr.dtype), vr).to(tl.float32) + tl.dot(p_l.to(vl.dtype), vl).to(tl.float32)
        m_i = m_ij_safe

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    tl.store(Out + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, (acc / l_safe[:, None]).to(Out.dtype.element_ty), mask=mask_m[:, None])
    tl.store(L2 + pid_b * stride_lb + pid_h * stride_lh + offs_m * stride_lt, m_i + tl.math.log2(l_safe), mask=mask_m)


@triton.jit
def _retcon_mva_v4_bwd_ret_dkdv_kernel(
    Q, KR, VR, PQ, UR, BKR, DO, L2, Delta,
    DKR, DVR, DUR, DBKR,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_bkb, stride_bkh, stride_bkt,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    CHUNK_C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_du = tl.arange(0, DU_PAD)
    mask_n = offs_n < T
    mask_du = offs_du < DU
    k_cid = offs_n // CHUNK_C
    k_cid_min = (pid_n * BLOCK_N) // CHUNK_C
    k_cid_max = tl.minimum(pid_n * BLOCK_N + BLOCK_N - 1, T - 1) // CHUNK_C
    log2e = 1.4426950408889634

    kb = pid_b * stride_kb + pid_h * stride_kh
    pqb = pid_b * stride_pqb + pid_h * stride_pqh
    bkb = pid_b * stride_bkb + pid_h * stride_bkh
    qb = pid_b * stride_qb + pid_h * stride_qh
    lb = pid_b * stride_lb + pid_h * stride_lh

    kr_scaled = (tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0).to(tl.float32) * sm_scale_log2).to(KR.dtype.element_ty)
    vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
    ur_fp32 = tl.load(UR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                      mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
    ur_log2 = (ur_fp32 * log2e).to(kr_scaled.dtype)
    bkr2 = tl.load(BKR + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e

    dkr = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dvr = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dur = tl.zeros([BLOCK_N, DU_PAD], dtype=tl.float32)
    dbkr = tl.zeros([BLOCK_N], dtype=tl.float32)

    lo_m = ((k_cid_min + 2) * CHUNK_C // BLOCK_M) * BLOCK_M
    pure_m = tl.minimum(T, ((k_cid_max + 2) * CHUNK_C + BLOCK_M - 1) // BLOCK_M * BLOCK_M)
    pure_m = tl.maximum(lo_m, pure_m)

    for start_m in range(lo_m, tl.minimum(pure_m, T), BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q_cid = offs_m // CHUNK_C
        is_ret = (k_cid[None, :] <= (q_cid[:, None] - 2)) & mask_m[:, None] & mask_n[None, :]

        q = tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(L2 + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(Delta + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        ref_m = tl.minimum(start_m + (BLOCK_M // 2), T - 1)
        p_ref_m = tl.load(PQ + pqb + ref_m * stride_pqt + offs_du * stride_pqd, mask=mask_du, other=0.0).to(tl.float32)
        pq_rel = (tl.load(PQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                          mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) - p_ref_m[None, :]).to(q.dtype)
        bkr_eff = bkr2 + tl.sum(ur_fp32 * (p_ref_m * log2e)[None, :], axis=1)

        qk2 = tl.dot(q, tl.trans(kr_scaled)).to(tl.float32) + tl.dot(pq_rel, tl.trans(ur_log2)).to(tl.float32) + bkr_eff[None, :]
        p = tl.where(is_ret, tl.math.exp2(qk2 - lse2[:, None]), 0.0)
        dvr += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
        ds = p * (tl.dot(do, tl.trans(vr)).to(tl.float32) - delta[:, None])
        ds_bf16 = ds.to(q.dtype)
        dbkr_m = tl.sum(ds, axis=0)
        dkr += tl.dot(tl.trans(ds_bf16), q).to(tl.float32)
        dur += tl.dot(tl.trans(ds_bf16), pq_rel).to(tl.float32) + dbkr_m[:, None] * p_ref_m[None, :]
        dbkr += dbkr_m

    for start_m in range(pure_m, T, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q = tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(L2 + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(Delta + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        ref_m = tl.minimum(start_m + (BLOCK_M // 2), T - 1)
        p_ref_m = tl.load(PQ + pqb + ref_m * stride_pqt + offs_du * stride_pqd, mask=mask_du, other=0.0).to(tl.float32)
        pq_rel = (tl.load(PQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                          mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) - p_ref_m[None, :]).to(q.dtype)
        bkr_eff = bkr2 + tl.sum(ur_fp32 * (p_ref_m * log2e)[None, :], axis=1)

        qk2 = tl.dot(q, tl.trans(kr_scaled)).to(tl.float32) + tl.dot(pq_rel, tl.trans(ur_log2)).to(tl.float32) + bkr_eff[None, :]
        p = tl.where(mask_m[:, None] & mask_n[None, :], tl.math.exp2(qk2 - lse2[:, None]), 0.0)
        dvr += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
        ds = p * (tl.dot(do, tl.trans(vr)).to(tl.float32) - delta[:, None])
        ds_bf16 = ds.to(q.dtype)
        dbkr_m = tl.sum(ds, axis=0)
        dkr += tl.dot(tl.trans(ds_bf16), q).to(tl.float32)
        dur += tl.dot(tl.trans(ds_bf16), pq_rel).to(tl.float32) + dbkr_m[:, None] * p_ref_m[None, :]
        dbkr += dbkr_m

    dkr *= sm_scale
    tl.store(DKR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dkr.to(DKR.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DVR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dvr.to(DVR.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DUR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd, dur, mask=mask_n[:, None] & mask_du[None, :])
    tl.store(DBKR + bkb + offs_n * stride_bkt, dbkr, mask=mask_n)


@triton.jit
def _retcon_mva_v4_bwd_live_dkdv_kernel(
    Q, KL, VL, PQ, UL, BKL, DO, L2, Delta,
    DKL, DVL, DUL, DBKL,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_bkb, stride_bkh, stride_bkt,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    CHUNK_C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_du = tl.arange(0, DU_PAD)
    mask_n = offs_n < T
    mask_du = offs_du < DU
    k_cid = offs_n // CHUNK_C
    k_cid_max = tl.minimum(pid_n * BLOCK_N + BLOCK_N - 1, T - 1) // CHUNK_C
    log2e = 1.4426950408889634

    kb = pid_b * stride_kb + pid_h * stride_kh
    pqb = pid_b * stride_pqb + pid_h * stride_pqh
    bkb = pid_b * stride_bkb + pid_h * stride_bkh
    qb = pid_b * stride_qb + pid_h * stride_qh
    lb = pid_b * stride_lb + pid_h * stride_lh

    kl_scaled = (tl.load(KL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0).to(tl.float32) * sm_scale_log2).to(KL.dtype.element_ty)
    vl = tl.load(VL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
    ul_fp32 = tl.load(UL + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                      mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
    ul_log2 = (ul_fp32 * log2e).to(kl_scaled.dtype)
    bkl2 = tl.load(BKL + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e

    dkl = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dvl = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dul = tl.zeros([BLOCK_N, DU_PAD], dtype=tl.float32)
    dbkl = tl.zeros([BLOCK_N], dtype=tl.float32)

    lo_m = (pid_n * BLOCK_N // BLOCK_M) * BLOCK_M
    hi_m = tl.minimum(T, ((k_cid_max + 2) * CHUNK_C + BLOCK_M - 1) // BLOCK_M * BLOCK_M)

    for start_m in range(lo_m, hi_m, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q_cid = offs_m // CHUNK_C
        is_live = (k_cid[None, :] >= (q_cid[:, None] - 1)) & (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]

        q = tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(L2 + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(Delta + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        ref_m = tl.minimum(start_m + (BLOCK_M // 2), T - 1)
        p_ref_m = tl.load(PQ + pqb + ref_m * stride_pqt + offs_du * stride_pqd, mask=mask_du, other=0.0).to(tl.float32)
        pq_rel = (tl.load(PQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                          mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) - p_ref_m[None, :]).to(q.dtype)
        bkl_eff = bkl2 + tl.sum(ul_fp32 * (p_ref_m * log2e)[None, :], axis=1)

        qk2 = tl.dot(q, tl.trans(kl_scaled)).to(tl.float32) + tl.dot(pq_rel, tl.trans(ul_log2)).to(tl.float32) + bkl_eff[None, :]
        p = tl.where(is_live, tl.math.exp2(qk2 - lse2[:, None]), 0.0)
        dvl += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
        ds = p * (tl.dot(do, tl.trans(vl)).to(tl.float32) - delta[:, None])
        ds_bf16 = ds.to(q.dtype)
        dbkl_m = tl.sum(ds, axis=0)
        dkl += tl.dot(tl.trans(ds_bf16), q).to(tl.float32)
        dul += tl.dot(tl.trans(ds_bf16), pq_rel).to(tl.float32) + dbkl_m[:, None] * p_ref_m[None, :]
        dbkl += dbkl_m

    dkl *= sm_scale
    tl.store(DKL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dkl.to(DKL.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DVL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dvl.to(DVL.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DUL + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd, dul, mask=mask_n[:, None] & mask_du[None, :])
    tl.store(DBKL + bkb + offs_n * stride_bkt, dbkl, mask=mask_n)


@triton.jit
def _retcon_mva_v4_bwd_dq_kernel(
    Q, KR, VR, KL, VL, PQ, UR, BKR, UL, BKL, DO, L2, Delta,
    DQ, DPQ,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_pqb, stride_pqh, stride_pqt, stride_pqd,
    stride_bkb, stride_bkh, stride_bkt,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    CHUNK_C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DU: tl.constexpr,
    DU_PAD: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    offs_du = tl.arange(0, DU_PAD)
    mask_m = offs_m < T
    mask_du = offs_du < DU
    q_cid = offs_m // CHUNK_C
    q_cid_min = (pid_m * BLOCK_M) // CHUNK_C
    log2e = 1.4426950408889634

    qb = pid_b * stride_qb + pid_h * stride_qh
    kb = pid_b * stride_kb + pid_h * stride_kh
    pqb = pid_b * stride_pqb + pid_h * stride_pqh
    bkb = pid_b * stride_bkb + pid_h * stride_bkh
    lb = pid_b * stride_lb + pid_h * stride_lh

    q_scaled = (tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0).to(tl.float32) * sm_scale_log2).to(Q.dtype.element_ty)
    do = tl.load(DO + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
    lse2 = tl.load(L2 + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
    delta = tl.load(Delta + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

    pq_fp32 = tl.load(PQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                      mask=mask_m[:, None] & mask_du[None, :], other=0.0).to(tl.float32) * log2e
    ref_m = tl.minimum(pid_m * BLOCK_M + (BLOCK_M // 2), T - 1)
    p_ref = tl.load(PQ + pqb + ref_m * stride_pqt + offs_du * stride_pqd, mask=mask_du, other=0.0).to(tl.float32) * log2e
    pq_rel = (pq_fp32 - p_ref[None, :]).to(q_scaled.dtype)

    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)
    dpq = tl.zeros([BLOCK_M, DU_PAD], dtype=tl.float32)

    hi = tl.minimum((pid_m + 1) * BLOCK_M, T)
    pure_ret_end = tl.maximum(0, (q_cid_min - 1) * CHUNK_C)
    pure_ret_blocks_end = (pure_ret_end // BLOCK_N) * BLOCK_N

    for start_n in range(0, pure_ret_blocks_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        ur_fp32 = tl.load(UR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                          mask=mask_du[None, :], other=0.0).to(tl.float32)
        ur_bf16 = ur_fp32.to(q_scaled.dtype)
        bkr_eff = tl.load(BKR + bkb + offs_n * stride_bkt).to(tl.float32) * log2e + tl.sum(ur_fp32 * p_ref[None, :], axis=1)

        qk2 = tl.dot(q_scaled, tl.trans(kr)).to(tl.float32) + tl.dot(pq_rel, tl.trans(ur_bf16)).to(tl.float32) + bkr_eff[None, :]
        p = tl.where(mask_m[:, None], tl.math.exp2(qk2 - lse2[:, None]), 0.0)
        ds_bf16 = (p * (tl.dot(do, tl.trans(vr)).to(tl.float32) - delta[:, None])).to(q_scaled.dtype)
        dq += tl.dot(ds_bf16, kr).to(tl.float32)
        dpq += tl.dot(ds_bf16, ur_bf16).to(tl.float32)

    for start_n in range(pure_ret_blocks_end, hi, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k_cid = offs_n // CHUNK_C
        is_ret = (k_cid[None, :] <= (q_cid[:, None] - 2)) & mask_m[:, None] & mask_n[None, :]
        is_live = (k_cid[None, :] >= (q_cid[:, None] - 1)) & (offs_m[:, None] >= offs_n[None, :]) & mask_m[:, None] & mask_n[None, :]

        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        ur_fp32 = tl.load(UR + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                          mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        ur_bf16 = ur_fp32.to(q_scaled.dtype)
        bkr_eff = tl.load(BKR + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e + tl.sum(ur_fp32 * p_ref[None, :], axis=1)
        qk_r = tl.dot(q_scaled, tl.trans(kr)).to(tl.float32) + tl.dot(pq_rel, tl.trans(ur_bf16)).to(tl.float32) + bkr_eff[None, :]
        p_r = tl.where(is_ret, tl.math.exp2(qk_r - lse2[:, None]), 0.0)
        ds_r = (p_r * (tl.dot(do, tl.trans(vr)).to(tl.float32) - delta[:, None])).to(q_scaled.dtype)
        dq += tl.dot(ds_r, kr).to(tl.float32)
        dpq += tl.dot(ds_r, ur_bf16).to(tl.float32)

        kl = tl.load(KL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vl = tl.load(VL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        ul_fp32 = tl.load(UL + pqb + offs_n[:, None] * stride_pqt + offs_du[None, :] * stride_pqd,
                          mask=mask_n[:, None] & mask_du[None, :], other=0.0).to(tl.float32)
        ul_bf16 = ul_fp32.to(q_scaled.dtype)
        bkl_eff = tl.load(BKL + bkb + offs_n * stride_bkt, mask=mask_n, other=0.0).to(tl.float32) * log2e + tl.sum(ul_fp32 * p_ref[None, :], axis=1)
        qk_l = tl.dot(q_scaled, tl.trans(kl)).to(tl.float32) + tl.dot(pq_rel, tl.trans(ul_bf16)).to(tl.float32) + bkl_eff[None, :]
        p_l = tl.where(is_live, tl.math.exp2(qk_l - lse2[:, None]), 0.0)
        ds_l = (p_l * (tl.dot(do, tl.trans(vl)).to(tl.float32) - delta[:, None])).to(q_scaled.dtype)
        dq += tl.dot(ds_l, kl).to(tl.float32)
        dpq += tl.dot(ds_l, ul_bf16).to(tl.float32)

    dq *= sm_scale
    tl.store(DQ + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, dq.to(DQ.dtype.element_ty), mask=mask_m[:, None])
    tl.store(DPQ + pqb + offs_m[:, None] * stride_pqt + offs_du[None, :] * stride_pqd, dpq, mask=mask_m[:, None] & mask_du[None, :])


class _RetconMVAv4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, chunk_c):
        q = q.contiguous()
        kr = kr.to(q.dtype).contiguous(); vr = vr.to(q.dtype).contiguous()
        kl = kl.to(q.dtype).contiguous(); vl = vl.to(q.dtype).contiguous()
        pq = pq.float().contiguous()
        ur = ur.float().contiguous(); bkr = bkr.float().contiguous()
        ul = ul.float().contiguous(); bkl = bkl.float().contiguous()
        B, H, T, D = q.shape
        DU = pq.shape[-1]
        DU_PAD = max(16, triton.next_power_of_2(DU))
        sm_scale = 1.0 / math.sqrt(D)
        sm_scale_log2 = sm_scale * LOG2E
        out = torch.empty_like(q)
        L2 = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
        BM, BN = (128, 32) if T >= 256 else (64, 32)
        _retcon_mva_v4_fwd_kernel[(triton.cdiv(T, BM), B * H)](
            q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, out, L2, sm_scale_log2,
            *q.stride(), *kr.stride(), *pq.stride(), *bkr.stride(), *L2.stride(),
            B, H, T, CHUNK_C=chunk_c, HEAD_DIM=D, DU=DU, DU_PAD=DU_PAD, BLOCK_M=BM, BLOCK_N=BN,
            num_warps=4, num_stages=2,
        )
        ctx.save_for_backward(q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, out, L2)
        ctx.sm_scale = sm_scale; ctx.sm_scale_log2 = sm_scale_log2; ctx.DU = DU; ctx.DU_PAD = DU_PAD; ctx.chunk_c = chunk_c
        return out

    @staticmethod
    def backward(ctx, do):
        q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, out, L2 = ctx.saved_tensors
        do = do.to(q.dtype).contiguous()
        B, H, T, D = q.shape
        delta = (do.float() * out.float()).sum(dim=-1).contiguous()
        dq = torch.empty_like(q); dpq = torch.empty_like(pq)
        dkr = torch.empty_like(kr); dvr = torch.empty_like(vr)
        dkl = torch.empty_like(kl); dvl = torch.empty_like(vl)
        dur = torch.empty_like(ur); dbkr = torch.empty_like(bkr)
        dul = torch.empty_like(ul); dbkl = torch.empty_like(bkl)
        _retcon_mva_v4_bwd_ret_dkdv_kernel[(triton.cdiv(T, 64), B * H)](
            q, kr, vr, pq, ur, bkr, do, L2, delta, dkr, dvr, dur, dbkr,
            ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *kr.stride(), *pq.stride(), *bkr.stride(), *L2.stride(),
            B, H, T, CHUNK_C=ctx.chunk_c, HEAD_DIM=D, DU=ctx.DU, DU_PAD=ctx.DU_PAD, BLOCK_M=64, BLOCK_N=64,
            num_warps=4, num_stages=2,
        )
        _retcon_mva_v4_bwd_live_dkdv_kernel[(triton.cdiv(T, 64), B * H)](
            q, kl, vl, pq, ul, bkl, do, L2, delta, dkl, dvl, dul, dbkl,
            ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *kl.stride(), *pq.stride(), *bkl.stride(), *L2.stride(),
            B, H, T, CHUNK_C=ctx.chunk_c, HEAD_DIM=D, DU=ctx.DU, DU_PAD=ctx.DU_PAD, BLOCK_M=64, BLOCK_N=64,
            num_warps=4, num_stages=2,
        )
        BM_Q, BN_Q, W_Q, S_Q = (128, 32, 8, 2) if T >= 1024 else (64, 32, 4, 1)
        _retcon_mva_v4_bwd_dq_kernel[(triton.cdiv(T, BM_Q), B * H)](
            q, kr, vr, kl, vl, pq, ur, bkr, ul, bkl, do, L2, delta, dq, dpq,
            ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *kr.stride(), *pq.stride(), *bkr.stride(), *L2.stride(),
            B, H, T, CHUNK_C=ctx.chunk_c, HEAD_DIM=D, DU=ctx.DU, DU_PAD=ctx.DU_PAD, BLOCK_M=BM_Q, BLOCK_N=BN_Q,
            num_warps=W_Q, num_stages=S_Q,
        )
        return dq, dkr, dvr, dkl, dvl, dpq, dur, dbkr, dul, dbkl, None


# =============================================================================
# 5. v4 ELITE-SPEED FUSED RETCON ENCODER FLASHATTENTION (~1.0x SDPA, O(T) VRAM!)
# =============================================================================

@triton.jit
def _retcon_enc_v4_fwd_kernel(
    Q, KR, VR, KL, VL, Out, L2,
    sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    CHUNK_C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < T
    q_cid = offs_m // CHUNK_C
    q_cid_min = (pid_m * BLOCK_M) // CHUNK_C
    q_cid_max = tl.minimum(pid_m * BLOCK_M + BLOCK_M - 1, T - 1) // CHUNK_C

    qb = pid_b * stride_qb + pid_h * stride_qh
    kb = pid_b * stride_kb + pid_h * stride_kh
    lb = pid_b * stride_lb + pid_h * stride_lh

    q_raw = tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
    q = (q_raw.to(tl.float32) * sm_scale_log2).to(Q.dtype.element_ty)
    m_i = tl.full([BLOCK_M], float("-inf"), dtype=tl.float32)
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    pure_ret_end = (q_cid_min * CHUNK_C // BLOCK_N) * BLOCK_N
    hi_la = tl.minimum((q_cid_max + 2) * CHUNK_C, T)

    for start_n in range(0, pure_ret_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        if USE_IEEE:
            qk = tl.dot(q, tl.trans(kr), input_precision="ieee")
        else:
            qk = tl.dot(q, tl.trans(kr)).to(tl.float32)
        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(mask_m, m_ij, 0.0)
        p = tl.math.exp2(qk - m_ij_safe[:, None])
        alpha = tl.where(mask_m, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if USE_IEEE:
            acc = acc * alpha[:, None] + tl.dot(p, vr, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p.to(vr.dtype), vr).to(tl.float32)
        m_i = m_ij_safe

    for start_n in range(pure_ret_end, hi_la, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k_cid = offs_n // CHUNK_C
        is_ret = (k_cid[None, :] <= q_cid[:, None]) & mask_n[None, :]
        is_live = (k_cid[None, :] == (q_cid[:, None] + 1)) & mask_n[None, :]
        valid = is_ret | is_live

        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        kl = tl.load(KL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vl = tl.load(VL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)

        if USE_IEEE:
            qk_r = tl.dot(q, tl.trans(kr), input_precision="ieee")
            qk_l = tl.dot(q, tl.trans(kl), input_precision="ieee")
        else:
            qk_r = tl.dot(q, tl.trans(kr)).to(tl.float32)
            qk_l = tl.dot(q, tl.trans(kl)).to(tl.float32)
        qk = tl.where(is_ret, qk_r, tl.where(is_live, qk_l, float("-inf")))

        m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
        m_ij_safe = tl.where(mask_m, m_ij, 0.0)
        p = tl.where(valid, tl.math.exp2(qk - m_ij_safe[:, None]), 0.0)
        p_r = tl.where(is_ret, p, 0.0)
        p_l = tl.where(is_live, p, 0.0)

        alpha = tl.where(mask_m, tl.math.exp2(m_i - m_ij_safe), 0.0)
        l_i = l_i * alpha + tl.sum(p, axis=1)
        if USE_IEEE:
            acc = acc * alpha[:, None] + tl.dot(p_r, vr, input_precision="ieee") + tl.dot(p_l, vl, input_precision="ieee")
        else:
            acc = acc * alpha[:, None] + tl.dot(p_r.to(vr.dtype), vr).to(tl.float32) + tl.dot(p_l.to(vl.dtype), vl).to(tl.float32)
        m_i = m_ij_safe

    l_safe = tl.where(l_i > 0.0, l_i, 1.0)
    tl.store(Out + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, (acc / l_safe[:, None]).to(Out.dtype.element_ty), mask=mask_m[:, None])
    tl.store(L2 + lb + offs_m * stride_lt, m_i + tl.math.log2(l_safe), mask=mask_m)


@triton.jit
def _retcon_enc_v4_bwd_ret_dkdv_kernel(
    Q, KR, VR, DO, L2, Delta, DKR, DVR,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    CHUNK_C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_n = offs_n < T
    k_cid = offs_n // CHUNK_C
    k_cid_min = (pid_n * BLOCK_N) // CHUNK_C
    k_cid_max = tl.minimum(pid_n * BLOCK_N + BLOCK_N - 1, T - 1) // CHUNK_C

    qb = pid_b * stride_qb + pid_h * stride_qh
    kb = pid_b * stride_kb + pid_h * stride_kh
    lb = pid_b * stride_lb + pid_h * stride_lh

    kr_scaled = (tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0).to(tl.float32) * sm_scale_log2).to(KR.dtype.element_ty)
    vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
    dkr = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dvr = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    lo_m = (k_cid_min * CHUNK_C // BLOCK_M) * BLOCK_M
    pure_m = tl.minimum(T, ((k_cid_max + 1) * CHUNK_C + BLOCK_M - 1) // BLOCK_M * BLOCK_M)
    pure_m = tl.maximum(lo_m, pure_m)

    for start_m in range(lo_m, pure_m, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q_cid = offs_m // CHUNK_C
        is_ret = (k_cid[None, :] <= q_cid[:, None]) & mask_m[:, None] & mask_n[None, :]

        q = tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(L2 + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(Delta + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        if USE_IEEE:
            qk2 = tl.dot(q, tl.trans(kr_scaled), input_precision="ieee")
            p = tl.where(is_ret, tl.math.exp2(qk2 - lse2[:, None]), 0.0)
            dvr += tl.dot(tl.trans(p), do, input_precision="ieee")
            ds = p * (tl.dot(do, tl.trans(vr), input_precision="ieee") - delta[:, None])
            dkr += tl.dot(tl.trans(ds), q, input_precision="ieee")
        else:
            qk2 = tl.dot(q, tl.trans(kr_scaled)).to(tl.float32)
            p = tl.where(is_ret, tl.math.exp2(qk2 - lse2[:, None]), 0.0)
            dvr += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            ds = (p * (tl.dot(do, tl.trans(vr)).to(tl.float32) - delta[:, None])).to(q.dtype)
            dkr += tl.dot(tl.trans(ds), q).to(tl.float32)

    for start_m in range(pure_m, T, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q = tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(L2 + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(Delta + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        if USE_IEEE:
            qk2 = tl.dot(q, tl.trans(kr_scaled), input_precision="ieee")
            p = tl.where(mask_m[:, None] & mask_n[None, :], tl.math.exp2(qk2 - lse2[:, None]), 0.0)
            dvr += tl.dot(tl.trans(p), do, input_precision="ieee")
            ds = p * (tl.dot(do, tl.trans(vr), input_precision="ieee") - delta[:, None])
            dkr += tl.dot(tl.trans(ds), q, input_precision="ieee")
        else:
            qk2 = tl.dot(q, tl.trans(kr_scaled)).to(tl.float32)
            p = tl.where(mask_m[:, None] & mask_n[None, :], tl.math.exp2(qk2 - lse2[:, None]), 0.0)
            dvr += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            ds = (p * (tl.dot(do, tl.trans(vr)).to(tl.float32) - delta[:, None])).to(q.dtype)
            dkr += tl.dot(tl.trans(ds), q).to(tl.float32)

    dkr *= sm_scale
    tl.store(DKR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dkr.to(DKR.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DVR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dvr.to(DVR.dtype.element_ty), mask=mask_n[:, None])


@triton.jit
def _retcon_enc_v4_bwd_live_dkdv_kernel(
    Q, KL, VL, DO, L2, Delta, DKL, DVL,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    CHUNK_C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_n = offs_n < T
    k_cid = offs_n // CHUNK_C
    k_cid_min = (pid_n * BLOCK_N) // CHUNK_C
    k_cid_max = tl.minimum(pid_n * BLOCK_N + BLOCK_N - 1, T - 1) // CHUNK_C

    qb = pid_b * stride_qb + pid_h * stride_qh
    kb = pid_b * stride_kb + pid_h * stride_kh
    lb = pid_b * stride_lb + pid_h * stride_lh

    kl_scaled = (tl.load(KL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0).to(tl.float32) * sm_scale_log2).to(KL.dtype.element_ty)
    vl = tl.load(VL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
    dkl = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
    dvl = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

    lo_m = (tl.maximum(0, k_cid_min - 1) * CHUNK_C // BLOCK_M) * BLOCK_M
    hi_m = tl.minimum(T, (k_cid_max * CHUNK_C + BLOCK_M - 1) // BLOCK_M * BLOCK_M)

    for start_m in range(lo_m, hi_m, BLOCK_M):
        offs_m = start_m + tl.arange(0, BLOCK_M)
        mask_m = offs_m < T
        q_cid = offs_m // CHUNK_C
        is_live = (k_cid[None, :] == (q_cid[:, None] + 1)) & mask_m[:, None] & mask_n[None, :]

        q = tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        do = tl.load(DO + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
        lse2 = tl.load(L2 + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
        delta = tl.load(Delta + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)

        if USE_IEEE:
            qk2 = tl.dot(q, tl.trans(kl_scaled), input_precision="ieee")
            p = tl.where(is_live, tl.math.exp2(qk2 - lse2[:, None]), 0.0)
            dvl += tl.dot(tl.trans(p), do, input_precision="ieee")
            ds = p * (tl.dot(do, tl.trans(vl), input_precision="ieee") - delta[:, None])
            dkl += tl.dot(tl.trans(ds), q, input_precision="ieee")
        else:
            qk2 = tl.dot(q, tl.trans(kl_scaled)).to(tl.float32)
            p = tl.where(is_live, tl.math.exp2(qk2 - lse2[:, None]), 0.0)
            dvl += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)
            ds = (p * (tl.dot(do, tl.trans(vl)).to(tl.float32) - delta[:, None])).to(q.dtype)
            dkl += tl.dot(tl.trans(ds), q).to(tl.float32)

    dkl *= sm_scale
    tl.store(DKL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dkl.to(DKL.dtype.element_ty), mask=mask_n[:, None])
    tl.store(DVL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, dvl.to(DVL.dtype.element_ty), mask=mask_n[:, None])


@triton.jit
def _retcon_enc_v4_bwd_dq_kernel(
    Q, KR, VR, KL, VL, DO, L2, Delta, DQ,
    sm_scale, sm_scale_log2,
    stride_qb, stride_qh, stride_qt, stride_qd,
    stride_kb, stride_kh, stride_kt, stride_kd,
    stride_lb, stride_lh, stride_lt,
    B, H, T,
    CHUNK_C: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    USE_IEEE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_bh = tl.program_id(1)
    pid_b = pid_bh // H
    pid_h = pid_bh % H

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    mask_m = offs_m < T
    q_cid = offs_m // CHUNK_C
    q_cid_min = (pid_m * BLOCK_M) // CHUNK_C
    q_cid_max = tl.minimum(pid_m * BLOCK_M + BLOCK_M - 1, T - 1) // CHUNK_C

    qb = pid_b * stride_qb + pid_h * stride_qh
    kb = pid_b * stride_kb + pid_h * stride_kh
    lb = pid_b * stride_lb + pid_h * stride_lh

    q_scaled = (tl.load(Q + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0).to(tl.float32) * sm_scale_log2).to(Q.dtype.element_ty)
    do = tl.load(DO + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, mask=mask_m[:, None], other=0.0)
    lse2 = tl.load(L2 + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
    delta = tl.load(Delta + lb + offs_m * stride_lt, mask=mask_m, other=0.0).to(tl.float32)
    dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

    pure_ret_end = (q_cid_min * CHUNK_C // BLOCK_N) * BLOCK_N
    hi_la = tl.minimum((q_cid_max + 2) * CHUNK_C, T)

    for start_n in range(0, pure_ret_end, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd)
        if USE_IEEE:
            qk2 = tl.dot(q_scaled, tl.trans(kr), input_precision="ieee")
            p = tl.where(mask_m[:, None], tl.math.exp2(qk2 - lse2[:, None]), 0.0)
            ds = p * (tl.dot(do, tl.trans(vr), input_precision="ieee") - delta[:, None])
            dq += tl.dot(ds, kr, input_precision="ieee")
        else:
            qk2 = tl.dot(q_scaled, tl.trans(kr)).to(tl.float32)
            p = tl.where(mask_m[:, None], tl.math.exp2(qk2 - lse2[:, None]), 0.0)
            ds = (p * (tl.dot(do, tl.trans(vr)).to(tl.float32) - delta[:, None])).to(q_scaled.dtype)
            dq += tl.dot(ds, kr).to(tl.float32)

    for start_n in range(pure_ret_end, hi_la, BLOCK_N):
        offs_n = start_n + tl.arange(0, BLOCK_N)
        mask_n = offs_n < T
        k_cid = offs_n // CHUNK_C
        is_ret = (k_cid[None, :] <= q_cid[:, None]) & mask_m[:, None] & mask_n[None, :]
        is_live = (k_cid[None, :] == (q_cid[:, None] + 1)) & mask_m[:, None] & mask_n[None, :]

        kr = tl.load(KR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vr = tl.load(VR + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        kl = tl.load(KL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        vl = tl.load(VL + kb + offs_n[:, None] * stride_kt + offs_d[None, :] * stride_kd, mask=mask_n[:, None], other=0.0)
        if USE_IEEE:
            p_r = tl.where(is_ret, tl.math.exp2(tl.dot(q_scaled, tl.trans(kr), input_precision="ieee") - lse2[:, None]), 0.0)
            dq += tl.dot(p_r * (tl.dot(do, tl.trans(vr), input_precision="ieee") - delta[:, None]), kr, input_precision="ieee")
            p_l = tl.where(is_live, tl.math.exp2(tl.dot(q_scaled, tl.trans(kl), input_precision="ieee") - lse2[:, None]), 0.0)
            dq += tl.dot(p_l * (tl.dot(do, tl.trans(vl), input_precision="ieee") - delta[:, None]), kl, input_precision="ieee")
        else:
            p_r = tl.where(is_ret, tl.math.exp2(tl.dot(q_scaled, tl.trans(kr)).to(tl.float32) - lse2[:, None]), 0.0)
            ds_r = (p_r * (tl.dot(do, tl.trans(vr)).to(tl.float32) - delta[:, None])).to(q_scaled.dtype)
            dq += tl.dot(ds_r, kr).to(tl.float32)
            p_l = tl.where(is_live, tl.math.exp2(tl.dot(q_scaled, tl.trans(kl)).to(tl.float32) - lse2[:, None]), 0.0)
            ds_l = (p_l * (tl.dot(do, tl.trans(vl)).to(tl.float32) - delta[:, None])).to(q_scaled.dtype)
            dq += tl.dot(ds_l, kl).to(tl.float32)

    dq *= sm_scale
    tl.store(DQ + qb + offs_m[:, None] * stride_qt + offs_d[None, :] * stride_qd, dq.to(DQ.dtype.element_ty), mask=mask_m[:, None])


class _RetconEncv4Fn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, kr, vr, kl, vl, chunk_c):
        q = q.contiguous()
        kr = kr.to(q.dtype).contiguous(); vr = vr.to(q.dtype).contiguous()
        kl = kl.to(q.dtype).contiguous(); vl = vl.to(q.dtype).contiguous()
        B, H, T, D = q.shape
        sm_scale = 1.0 / math.sqrt(D)
        sm_scale_log2 = sm_scale * LOG2E
        out = torch.empty_like(q)
        L2 = torch.empty((B, H, T), device=q.device, dtype=torch.float32)
        use_ieee = (q.dtype == torch.float32)
        if use_ieee:
            BM, BN, STG = 32, 32, 1
        else:
            BM, BN, STG = (128, 32, 2) if T >= 256 else (64, 32, 2)
        _retcon_enc_v4_fwd_kernel[(triton.cdiv(T, BM), B * H)](
            q, kr, vr, kl, vl, out, L2, sm_scale_log2,
            *q.stride(), *kr.stride(), *L2.stride(),
            B, H, T, CHUNK_C=chunk_c, HEAD_DIM=D, USE_IEEE=use_ieee, BLOCK_M=BM, BLOCK_N=BN,
            num_warps=4, num_stages=STG,
        )
        ctx.save_for_backward(q, kr, vr, kl, vl, out, L2)
        ctx.sm_scale = sm_scale; ctx.sm_scale_log2 = sm_scale_log2; ctx.chunk_c = chunk_c; ctx.use_ieee = use_ieee
        return out

    @staticmethod
    def backward(ctx, do):
        q, kr, vr, kl, vl, out, L2 = ctx.saved_tensors
        do = do.to(q.dtype).contiguous()
        B, H, T, D = q.shape
        delta = (do.float() * out.float()).sum(dim=-1).contiguous()
        dq = torch.empty_like(q)
        dkr = torch.empty_like(kr); dvr = torch.empty_like(vr)
        dkl = torch.empty_like(kl); dvl = torch.empty_like(vl)
        if ctx.use_ieee:
            BM_K, BN_K, BM_Q, BN_Q, STG = 32, 32, 32, 32, 1
        else:
            BM_K, BN_K, BM_Q, BN_Q, STG = 64, 64, 64, 32, 2
        _retcon_enc_v4_bwd_ret_dkdv_kernel[(triton.cdiv(T, BN_K), B * H)](
            q, kr, vr, do, L2, delta, dkr, dvr, ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *kr.stride(), *L2.stride(),
            B, H, T, CHUNK_C=ctx.chunk_c, HEAD_DIM=D, USE_IEEE=ctx.use_ieee, BLOCK_M=BM_K, BLOCK_N=BN_K,
            num_warps=4, num_stages=STG,
        )
        _retcon_enc_v4_bwd_live_dkdv_kernel[(triton.cdiv(T, BN_K), B * H)](
            q, kl, vl, do, L2, delta, dkl, dvl, ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *kl.stride(), *L2.stride(),
            B, H, T, CHUNK_C=ctx.chunk_c, HEAD_DIM=D, USE_IEEE=ctx.use_ieee, BLOCK_M=BM_K, BLOCK_N=BN_K,
            num_warps=4, num_stages=STG,
        )
        _retcon_enc_v4_bwd_dq_kernel[(triton.cdiv(T, BM_Q), B * H)](
            q, kr, vr, kl, vl, do, L2, delta, dq, ctx.sm_scale, ctx.sm_scale_log2,
            *q.stride(), *kr.stride(), *L2.stride(),
            B, H, T, CHUNK_C=ctx.chunk_c, HEAD_DIM=D, USE_IEEE=ctx.use_ieee, BLOCK_M=BM_Q, BLOCK_N=BN_Q,
            num_warps=4, num_stages=STG,
        )
        return dq, dkr, dvr, dkl, dvl, None


def retcon_enc_flash_attn(q, kr, vr, kl, vl, chunk_c):
    """Fused Triton FlashAttention-2 for Retcon Encoder (k_cid <= q_cid on ret, k_cid == q_cid+1 on live; zero 2T concat!)."""
    return _RetconEncv4Fn.apply(q, kr, vr, kl, vl, chunk_c)
