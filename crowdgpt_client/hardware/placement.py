"""Choose activation precision and budget resident transformer weights."""

import os

import torch


# Inline in client.py below this line.
def _bf16_emulated_rocm():
    """True on ROCm GPUs where bf16 is software-emulated rather than native: RDNA1/RDNA2
    (gfx10xx — gfx1010..gfx1036) has no bf16 arithmetic in the ISA, so rocBLAS emulates the
    GEMMs and every bf16 elementwise op pays convert overhead. Measured on gfx1030 (PRO V620,
    ROCm 6.4, bs=2 sl=2048 full-model fwd+bwd+adamw32): emulated-bf16 autocast runs 332 tok/s
    vs 1596 tok/s for fp32 — 4.8x slower; raw GEMM 9.6-11.0 TFLOPS bf16 vs 15.8-19.3 fp32.
    The family-wide claim is inferred from the ISA (no RDNA1/2 part has native bf16; RDNA3 is
    gfx11xx and CDNA2+ is gfx90a/gfx94x, both native), not measured on every variant. fp32 is
    the faster, equally-valid path on gfx10xx, so autocast-bf16 is skipped there by default.
    CROWDGPT_AUTOCAST=bf16 forces bf16 anyway; CROWDGPT_AUTOCAST=fp32 forces fp32 everywhere."""
    try:
        gfx = str(getattr(torch.cuda.get_device_properties(0), "gcnArchName", "") or "").split(":")[0]
    except Exception:
        return False
    return gfx.startswith("gfx10")


def _pick_autocast(backend):
    if backend in ("DIRECTML", "CPU"):
        return False, None
    force = (os.environ.get("CROWDGPT_AUTOCAST") or "auto").strip().lower()
    if force == "fp32":
        return False, None
    try:
        if backend in ("CUDA", "ROCM") and torch.cuda.is_available():
            # ROCm gfx10xx (RDNA1/2): bf16 "works" but is emulated and pathologically slow;
            # prefer fp32 unless bf16 is explicitly forced via CROWDGPT_AUTOCAST.
            skip = backend == "ROCM" and force != "bf16" and _bf16_emulated_rocm()
            if not skip and torch.cuda.is_bf16_supported():
                return True, torch.bfloat16
        if backend == "XPU" and hasattr(torch, "xpu") and torch.xpu.is_bf16_supported():
            return True, torch.bfloat16
    except Exception:
        pass
    return False, None


def training_precision(native, target):
    """Return autocast, dtype and activation bytes, or None for an incompatible cohort."""
    enabled, dtype = native
    if target and target != "any":
        if target == "bf16" and not enabled:
            return None
        if target != "bf16" and enabled:
            enabled, dtype = False, None
    return enabled, dtype, 2 if enabled else 4


class PlacementBudget:
    def __init__(self, *, layers, dim, hidden, vocab, block_params, reserve_gb):
        self.layers = layers
        self.dim = dim
        self.hidden = hidden
        self.vocab = vocab
        self.block_params = block_params
        self.reserve_gb = reserve_gb

    def fixed_bytes(self, bs, sl, lc, cd):
        """GPU bytes every placement needs whatever stays resident: activations, two streamed blocks,
        the loss chunk's logits and the allocator reserve."""
        return (
            self.layers * bs * sl * self.dim * 4
            + bs * sl * (self.dim * 12 + self.hidden * 3) * 4
            + self.block_params * cd * 2
            + bs * lc * self.vocab * 4 * 3
            + int(self.reserve_gb * 1024**3)
        )

    def plan(self, device, backend_name, budget_gb, bs, sl, u8, loss_chunk, act_bytes, offload):
        if backend_name == "ROCM":
            try:
                rocm_chunk = max(64, min(512, int(os.environ.get("CROWDGPT_ROCM_LOSS_CHUNK", "128"))))
            except ValueError:
                rocm_chunk = 128
            loss_chunk = min(loss_chunk, rocm_chunk)
        if device is None or device.type == "cpu":
            return False, 0, loss_chunk
        GB = 1024**3
        cd = act_bytes if act_bytes is not None else (2 if device.type in ("cuda", "xpu") else 4)
        budget = int(max(0.0, budget_gb) * GB)
        per_block = self.block_params
        head_params = self.vocab * self.dim
        opt_b = 0 if offload else (2 if u8 else 8)  # offload: Adam state lives in host RAM

        def fixed_cost(lc):
            return self.fixed_bytes(bs, sl, lc, cd)

        blk_res = per_block * (4 + 4 + opt_b)
        head_res = head_params * (4 + 4 + opt_b)
        head_stream = head_params * cd * 2
        lc = loss_chunk
        while lc > 32 and budget - fixed_cost(lc) <= head_stream:
            lc //= 2
        fixed = fixed_cost(lc)
        remaining = budget - fixed
        head_gpu, n = False, 0
        if remaining > head_stream:
            n = int((remaining - head_stream) // blk_res)
            n = max(0, min(self.layers, n))
            if n == self.layers and remaining >= self.layers * blk_res + head_res:
                head_gpu = True
            elif remaining >= head_res + blk_res:
                # Keeping the head on the GPU is cheaper than offloading it and
                # copying it back every step; stream the blocks that do not fit.
                n = max(0, min(self.layers - 1, int((remaining - head_res) // blk_res)))
                head_gpu = True
        if backend_name == "DIRECTML":
            head_gpu, n = False, min(n, 2)
        return head_gpu, n, lc
