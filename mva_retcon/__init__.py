"""Millennium Vector Attention (MVA) and Weight-Shared Dual-Stream Retcon Layers."""
from .kernels import (
    canon4_residual_triton,
    fox_flash_attn,
    mva_flash_attn,
    retcon_enc_flash_attn,
    retcon_mva_flash_attn,
)
from .layers import (
    CanonRetconMVALM,
    CausalCanon,
    MillenniumVectorAttention,
    RetconMVALayer,
    RMSNorm,
)

__all__ = [
    "RMSNorm",
    "CausalCanon",
    "MillenniumVectorAttention",
    "RetconMVALayer",
    "CanonRetconMVALM",
    "canon4_residual_triton",
    "fox_flash_attn",
    "mva_flash_attn",
    "retcon_enc_flash_attn",
    "retcon_mva_flash_attn",
]
