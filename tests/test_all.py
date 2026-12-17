"""Standalone verification suite for mva-retcon (causality + GPU/CPU parity)."""
import torch
from mva_retcon import CanonRetconMVALM


def main():
    assert torch.cuda.is_available(), "CUDA required for Triton kernel verification"
    dev = torch.device("cuda:0")
    print("Device:", torch.cuda.get_device_name(0))

    for name, start_dual in [("Canon-MVA", 8), ("Canon-Retcon-MVA", 3)]:
        m_gpu = CanonRetconMVALM(start_dual=start_dual, retcon_chunk=4).to(dev).eval()
        m_cpu = CanonRetconMVALM(start_dual=start_dual, retcon_chunk=4).eval()
        m_cpu.load_state_dict({k: v.cpu() for k, v in m_gpu.state_dict().items()})

        T, t0 = 64, 29
        x1 = torch.randint(0, 4096, (2, T), device=dev)
        x2 = x1.clone()
        x2[:, t0 + 1:] = torch.randint(0, 4096, (2, T - t0 - 1), device=dev)

        # 1. Exact fp32 GPU Triton vs CPU reference parity
        with torch.no_grad():
            diff_fp32 = (m_gpu(x1).cpu() - m_cpu(x1.cpu())).abs().max().item()
        assert diff_fp32 < 1e-3, f"{name} fp32 parity failed: {diff_fp32}"

        # 2. Strict zero-leakage causality in CUDA bf16 autocast
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            leak = (m_gpu(x1)[:, :t0 + 1].float() - m_gpu(x2)[:, :t0 + 1].float()).abs().max().item()

        m_gpu.train()
        grads = {}
        def hk(mod, inp, out):
            out.retain_grad()
            grads["emb"] = out
        h = m_gpu.emb.register_forward_hook(hk)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            m_gpu(x1)[:, t0, :].float().sum().backward()
        h.remove()
        fgrad = grads["emb"].grad[:, t0 + 1:].abs().max().item()

        print(f"PASS {name:18s}: fp32_diff={diff_fp32:.2e}  max_leak={leak:.1e}  future_grad={fgrad:.1e}")
        assert leak == 0.0 and fgrad == 0.0


if __name__ == "__main__":
    main()
