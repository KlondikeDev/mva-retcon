# Millennium Vector Attention & Retcon Layers (`mva-retcon`)

Official PyTorch + Triton FlashAttention-2 implementation for **"Millennium Vector Attention and Retcon Layers"** (Joseph Jones, 2026).

- **Millennium Vector Attention (MVA):** Vector-addressed topic forgetting + query-time topic waking directly inside softmax attention ($d_u=8$ simplex topic vectors, emergent $0.5\text{–}3500$-token intra-layer half-lives, $8\times$ zero-shot length extrapolation).
- **Weight-Shared Dual-Stream Retcon Layers (`Retcon-First`):** Bounded 1-chunk lookahead retroactive context revision with shared QKV/MLP weights and proven $0.0$ future leakage.
- **Fused Triton v4 Kernels (`O(T)` VRAM to 32K+):** Midpoint shift-anchored `bf16` Tensor Cores, register-split dual-stream backward, fused Retcon encoder (`retcon_enc_flash_attn`), and layout-native `canon4_residual_triton`. Faster than PyTorch C++ FlashAttention-2 at `T=512` (`0.77×` SDPA for MVA, `0.64×` for Retcon-Enc), delivering **$2.6\times$–$2.9\times$** full-model training speedups.

## Quickstart

```bash
pip install -e .
```

```python
import torch
from mva_retcon import CanonRetconMVALM

# Unified Canon-Retcon-MVA (layers 0-2 causal MVA, layers 3-7 dual-stream Retcon-First MVA)
model = CanonRetconMVALM(
    vocab_size=4096, d=256, n_heads=4, f=688,
    n_layers=8, start_dual=3, retcon_chunk=4, d_u=8,
).cuda()

x = torch.randint(0, 4096, (4, 512), device="cuda")
with torch.amp.autocast("cuda", dtype=torch.bfloat16):
    logits = model(x)  # (4, 512, 4096), strictly causal, O(T) VRAM!
```

For a **1×-FLOPs drop-in attention replacement** (Canon-MVA without Retcon), simply pass `start_dual=8` or use `MillenniumVectorAttention` directly.

## Headline Results (`~8.17M` params, 500M tokens, RTX 3060)

| Architecture | Params | Val Loss ↓ | 7-Task Avg (%) ↑ | LAMBADA Acc (%) ↑ | WinoGrande (%) ↑ | `T=4096` (8×) ↓ |
|---|---:|---:|---:|---:|---:|---:|
| Base Transformer (RoPE) | 7.48M | 2.9976 | 35.59 | 14.38 | 52.25 | 4.9071 |
| Gated DeltaNet-2 (3:1) | 8.09M | 2.9338 | 35.50 | 15.12 | 50.43 | — |
| Kimi Delta Attention (3:1) | 8.14M | 2.9213 | 36.15 | 15.35 | 52.17 | 2.8743 |
| KDA + Retcon-First | 8.15M | 2.8995 | 36.52 | 15.87 | 51.14 | 2.9936 |
| Canon-Base (Canon + QKNorm + OGate) | 8.17M | 2.8992 | 36.07 | 14.55 | 51.22 | 3.5476 |
| Canon-Retcon-Base (`+Retcon`) | 8.17M | 2.8793 | 36.66 | 17.66 | 51.70 | 3.6410 |
| Canon-FoX (1-D, 2-seed) | 8.17M | 2.8813 | 36.38 ± 0.29 | 15.52 ± 0.32 | 51.42 ± 1.46 | 2.7655 |
| Canon-MVA (8-D, 2-seed) | 8.17M | 2.8826 | 36.57 ± 0.02 | 14.88 ± 0.10 | **52.96 ± 0.16** | **2.7600** |
| **Canon-Retcon-MVA (2-seed)** | **8.18M** | **2.8688** | **36.78 ± 0.16** | **18.09 ± 0.06** | 51.02 ± 0.59 | 2.8138 |

*(7-Task Avg = unweighted mean of HellaSwag, ARC-Easy, ARC-Challenge, PIQA, SciQ, WinoGrande, and LAMBADA-OpenAI.)*

## Verification

```bash
python tests/test_all.py
```

Verifies exact `fp32` IEEE parity (`< 2e-4`), `bf16` parity, and strict zero-leakage causality (`max_leak = 0.0`, `future_grad = 0.0`) on CUDA.

## Citation

```bibtex
@article{jones2026mva,
  title={Millennium Vector Attention and Retcon Layers},
  author={Jones, Joseph},
  year={2026}
}
```
