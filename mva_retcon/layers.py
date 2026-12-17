"""Clean, standalone PyTorch + Triton modules for Millennium Vector Attention (MVA)
and Weight-Shared Dual-Stream Retcon Layers (Retcon-First).

Drop-in usage:
    from mva_retcon import MillenniumVectorAttention, RetconMVALayer, CanonRetconMVALM
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .kernels import (
    canon4_residual_triton,
    mva_flash_attn,
    retcon_enc_flash_attn,
    retcon_mva_flash_attn,
)


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.w = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        f = x.float()
        return (f * torch.rsqrt(f.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.w


def rope_tables(T: int, hd: int, device: torch.device, theta: float = 10000.0):
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, device=device).float() / hd)
    f = torch.arange(T, device=device).float()[:, None] * inv
    return f.cos()[None, None], f.sin()[None, None]


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.float().chunk(2, -1)
    return torch.cat([a * cos - b * sin, a * sin + b * cos], -1).to(x.dtype)


class CausalCanon(nn.Module):
    """Residual causal depthwise conv-4 (Allen-Zhu, 2025) with fused Triton (B, T, D) kernel."""

    def __init__(self, dim: int, k: int = 4):
        super().__init__()
        self.k = k
        self.conv = nn.Conv1d(dim, dim, kernel_size=k, groups=dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.is_cuda and self.k == 4:
            return canon4_residual_triton(x, self.conv.weight)
        xt = x.transpose(1, 2)
        return x + self.conv(F.pad(xt, (self.k - 1, 0))).transpose(1, 2)


class SwiGLUMLP(nn.Module):
    def __init__(self, d: int, f: int, canon: bool = True):
        super().__init__()
        self.w12 = nn.Linear(d, 2 * f, bias=False)
        self.w3 = nn.Linear(f, d, bias=False)
        self.canon_d = CausalCanon(f) if canon else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, -1)
        h = F.silu(a) * b
        if self.canon_d is not None:
            h = self.canon_d(h)
        return self.w3(h)


class MillenniumVectorAttention(nn.Module):
    """Drop-in Millennium Vector Attention (MVA) with O(T) fused Triton FlashAttention-2.

    Logits:
        l_{i,j} = (q_i . k_j) / sqrt(d_h) + s_j + (P_i - P_j) . u_j + w_i . u_j
    where:
        u_j in Delta^{d_u-1}   (write-time simplex topic assignment)
        P_i = cumsum(log_sigmoid(f_t)) <= 0   (per-topic cumulative log-retention)
        w_i = 4 * tanh(W_w x_i)               (query-time topic-wake resonance)
        s_j = W_s x_j                         (write-time salience)
    """

    def __init__(
        self,
        d: int,
        n_heads: int,
        d_u: int = 8,
        wake: bool = True,
        qk_norm: bool = True,
        ogate: bool = True,
        canon: bool = True,
    ):
        super().__init__()
        assert d % n_heads == 0
        self.h = n_heads
        self.hd = d // n_heads
        self.d_u = d_u
        self.wake = wake

        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.canon_b = CausalCanon(3 * d) if canon else None
        self.q_norm = RMSNorm(self.hd) if qk_norm else None
        self.k_norm = RMSNorm(self.hd) if qk_norm else None
        self.ogate = nn.Linear(d, d, bias=True) if ogate else None

        self.mva_u = nn.Linear(d, n_heads * d_u, bias=True)
        self.mva_f = nn.Linear(d, n_heads * d_u, bias=True)
        self.mva_s = nn.Linear(d, n_heads, bias=True)
        self.mva_w = nn.Linear(d, n_heads * d_u, bias=True) if wake else None
        self.reset_mva_biases()

    def reset_mva_biases(self):
        """Open-gate staggered forget initialization across [1.5, 5.0] + open output gate (+1.5)."""
        with torch.no_grad():
            stagger = torch.linspace(1.5, 5.0, self.d_u).repeat(self.h)
            self.mva_f.bias.copy_(stagger)
            self.mva_u.bias.zero_()
            self.mva_s.bias.zero_()
            if self.mva_w is not None:
                self.mva_w.bias.zero_()
            if self.ogate is not None:
                self.ogate.bias.fill_(1.5)

    def _split(self, t: torch.Tensor) -> torch.Tensor:
        B, T, _ = t.shape
        return t.view(B, T, self.h, self.hd).transpose(1, 2)

    def proj_qkv(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, need_q: bool = True):
        d = x.shape[-1]
        qkv = self.qkv(x)
        if self.canon_b is not None:
            qkv = self.canon_b(qkv)
        q, k, v = (self._split(t) for t in qkv.split(d, -1))
        if self.q_norm is not None:
            if need_q:
                q = self.q_norm(q)
            k = self.k_norm(k)
        return (apply_rope(q, cos, sin) if need_q else None), apply_rope(k, cos, sin), v

    def mva_query_state(self, x_q: torch.Tensor):
        B, T, _ = x_q.shape
        f = self.mva_f(x_q).float().view(B, T, self.h, self.d_u).transpose(1, 2)
        P = torch.cumsum(F.logsigmoid(f), dim=2)
        if self.mva_w is not None:
            W = 4.0 * torch.tanh(self.mva_w(x_q).float().view(B, T, self.h, self.d_u).transpose(1, 2))
            Pq = P + W
        else:
            Pq = P
        return P, Pq

    def mva_key_terms(self, P: torch.Tensor, x_kv: torch.Tensor):
        B, T, _ = x_kv.shape
        u = torch.softmax(self.mva_u(x_kv).float().view(B, T, self.h, self.d_u).transpose(1, 2), dim=-1)
        s = self.mva_s(x_kv).float().view(B, T, self.h).transpose(1, 2)
        bk = s - (P * u).sum(dim=-1)
        return u, bk

    def finish_out(self, y: torch.Tensor, x_q: torch.Tensor) -> torch.Tensor:
        B, T, d = x_q.shape
        out = y.transpose(1, 2).reshape(B, T, d)
        if self.ogate is not None:
            out = out * torch.sigmoid(self.ogate(x_q))
        return self.o(out)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        q, k, v = self.proj_qkv(x, cos, sin)
        P, Pq = self.mva_query_state(x)
        u, bk = self.mva_key_terms(P, x)
        if q.is_cuda:
            y = mva_flash_attn(q, k, v, Pq, u, bk)
        else:
            T = x.shape[1]
            bias = torch.matmul(Pq, u.transpose(-1, -2)) + bk[:, :, None, :]
            causal = torch.ones(T, T, dtype=torch.bool, device=x.device).tril()
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=bias.masked_fill(~causal, float("-inf")).to(q.dtype))
        return self.finish_out(y, x)


class RetconMVALayer(nn.Module):
    """Transformer layer supporting both single-stream causal MVA and weight-shared
    Dual-Stream Retcon-First MVA (strict zero-leakage causality, O(T) VRAM on CUDA).
    """

    def __init__(
        self,
        d: int,
        n_heads: int,
        f: int,
        dual: bool = True,
        d_u: int = 8,
        canon: bool = True,
    ):
        super().__init__()
        self.dual = dual
        self.n1, self.n2 = RMSNorm(d), RMSNorm(d)
        self.canon_a = CausalCanon(d) if canon else None
        self.canon_c = CausalCanon(d) if canon else None
        self.attn = MillenniumVectorAttention(d, n_heads, d_u=d_u, canon=canon)
        self.mlp = SwiGLUMLP(d, f, canon=canon)
        if dual:
            self.ret_n1, self.ret_n2 = RMSNorm(d), RMSNorm(d)
            self.ret_kv_norm = RMSNorm(d)
            self.ret_emb = nn.Parameter(torch.zeros(d))

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        h1 = self.n1(x)
        if self.canon_a is not None:
            h1 = self.canon_a(h1)
        x = x + self.attn(h1, cos, sin)
        h2 = self.n2(x)
        if self.canon_c is not None:
            h2 = self.canon_c(h2)
        return x + self.mlp(h2)

    def forward_dual(
        self,
        x_live: torch.Tensor,
        x_ret: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        chunk_c: int = 4,
    ):
        hn_live = self.n1(x_live)
        hn_ret = self.ret_n1(x_ret) + self.ret_emb
        if self.canon_a is not None:
            hn_live = self.canon_a(hn_live)
            hn_ret = self.canon_a(hn_ret)

        ql, kl, vl = self.attn.proj_qkv(hn_live, cos, sin)
        qr, kr, vr = self.attn.proj_qkv(hn_ret, cos, sin)

        # Pass 1: Retcon Encoder (settled chunks <= c from ret + 1-chunk lookahead c+1 from live)
        if qr.is_cuda:
            yr = retcon_enc_flash_attn(qr, kr, vr, kl, vl, chunk_c)
        else:
            T = x_live.shape[1]
            cid = torch.arange(T, device=x_live.device) // chunk_c
            m_ret = torch.cat([cid[None, :] <= cid[:, None], cid[None, :] == (cid[:, None] + 1)], dim=1)
            yr = F.scaled_dot_product_attention(qr, torch.cat([kr, kl], dim=2), torch.cat([vr, vl], dim=2), attn_mask=m_ret)

        x_ret_new = x_ret + self.attn.finish_out(yr, hn_ret)
        h2r = self.ret_n2(x_ret_new)
        if self.canon_c is not None:
            h2r = self.canon_c(h2r)
        x_ret_new = x_ret_new + self.mlp(h2r)

        # Pass 2: Live Decoder (Retcon-First: re-project updated settled KV for chunks <= c-2, live causal for >= c-1)
        hn_ret_kv = self.ret_kv_norm(x_ret_new)
        if self.canon_a is not None:
            hn_ret_kv = self.canon_a(hn_ret_kv)
        _, kr_live, vr_live = self.attn.proj_qkv(hn_ret_kv, cos, sin, need_q=False)

        P, Pq = self.attn.mva_query_state(hn_live)
        ur, bkr = self.attn.mva_key_terms(P, hn_ret_kv)
        ul, bkl = self.attn.mva_key_terms(P, hn_live)
        if ql.is_cuda:
            yl = retcon_mva_flash_attn(ql, kr_live, vr_live, kl, vl, Pq, ur, bkr, ul, bkl, chunk_c)
        else:
            T = x_live.shape[1]
            idx = torch.arange(T, device=x_live.device)
            cid = idx // chunk_c
            causal = idx[:, None] >= idx[None, :]
            m_live = torch.cat([cid[None, :] <= (cid[:, None] - 2), (cid[None, :] >= (cid[:, None] - 1)) & causal], dim=1)
            br = torch.matmul(Pq, ur.transpose(-1, -2)) + bkr[:, :, None, :]
            bl = torch.matmul(Pq, ul.transpose(-1, -2)) + bkl[:, :, None, :]
            mask = torch.cat([br, bl], dim=-1).masked_fill(~m_live, float("-inf")).to(ql.dtype)
            yl = F.scaled_dot_product_attention(ql, torch.cat([kr_live, kl], dim=2), torch.cat([vr_live, vl], dim=2), attn_mask=mask)

        x_live_new = x_live + self.attn.finish_out(yl, hn_live)
        h2l = self.n2(x_live_new)
        if self.canon_c is not None:
            h2l = self.canon_c(h2l)
        x_live_new = x_live_new + self.mlp(h2l)
        return x_live_new, x_ret_new


class CanonRetconMVALM(nn.Module):
    """Complete Canon-Retcon-MVA (or Canon-MVA with start_dual=n_layers) Language Model."""

    def __init__(
        self,
        vocab_size: int = 4096,
        d: int = 256,
        n_heads: int = 4,
        f: int = 688,
        n_layers: int = 8,
        start_dual: int = 3,
        retcon_chunk: int = 4,
        d_u: int = 8,
        canon: bool = True,
    ):
        super().__init__()
        self.d, self.h = d, n_heads
        self.start_dual = start_dual
        self.retcon_chunk = retcon_chunk
        self.emb = nn.Embedding(vocab_size, d)
        self.blocks = nn.ModuleList(
            RetconMVALayer(d, n_heads, f, dual=(i >= start_dual), d_u=d_u, canon=canon)
            for i in range(n_layers)
        )
        self.norm = RMSNorm(d)
        self.apply(self._init_weights)
        for n, p in self.named_parameters():
            if n.endswith(("o.weight", "w3.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * n_layers))
        for mod in self.modules():
            if isinstance(mod, MillenniumVectorAttention):
                mod.reset_mva_biases()

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        T = idx.shape[1]
        cos, sin = rope_tables(T, self.d // self.h, idx.device)
        x_live = self.emb(idx)
        x_ret = None
        for i, blk in enumerate(self.blocks):
            if i < self.start_dual:
                x_live = blk(x_live, cos, sin)
            else:
                if x_ret is None:
                    x_ret = x_live
                x_live, x_ret = blk.forward_dual(x_live, x_ret, cos, sin, self.retcon_chunk)
        return F.linear(self.norm(x_live), self.emb.weight)
