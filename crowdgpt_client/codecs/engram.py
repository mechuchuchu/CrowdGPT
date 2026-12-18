"""Engram row selection and row-major Q4 encoding."""

import math

import numpy as np
import torch

# Inline in client.py below this line.
ENGRAM_Q4_BLOCK = 128                # per-block symmetric 4-bit quantization group size
ENGRAM_Q4_LEVELS = 7                 # signed levels in [-7, +7], stored as nibble (q + 8)


def _select_rows_by_mass(masses, max_frac=0.10, mass_frac=0.995):
    """Tensor-free core of the engram row selection.

    Chooses the smallest prefix of rows sorted by update mass that covers
    ``mass_frac`` of the total, capped at ``max_frac`` of the table. Returns
    ``(indices, covered, omitted)``; the omitted fraction bounds the per-lookup
    L1 error when a token hits a dropped row, because each row's update norm is
    at most the omitted mass.
    """
    n = len(masses)
    if n == 0: return [], 0.0, 0.0
    total = float(sum(masses))
    if not math.isfinite(total) or total <= 0.0: return [], 0.0, 0.0
    max_frac = min(1.0, max(0.0, float(max_frac)))
    mass_frac = min(1.0, max(0.0, float(mass_frac)))
    budget = max(1, int(math.floor(n * max_frac)))
    order = sorted(range(n), key=lambda i: -masses[i])  # stable: equal masses keep row order
    target = total * mass_frac
    need = budget; running = 0.0
    for k, i in enumerate(order[:budget], 1):
        running += masses[i]
        if running >= target: need = k; break
    keep = min(n, budget, max(1, need))
    selected = [i for i in order[:keep] if masses[i] > 1e-8]
    if not selected: return [], 0.0, 0.0
    covered = float(sum(masses[i] for i in selected)) / total
    return selected, covered, max(0.0, 1.0 - covered)

def _engram_select_rows(row_mass, max_frac=0.10, mass_frac=0.995):
    n = int(row_mass.numel())
    if n == 0: return torch.empty(0, dtype=torch.long), 0.0, 0.0
    idx, covered, omitted = _select_rows_by_mass(row_mass.tolist(), max_frac=max_frac, mass_frac=mass_frac)
    if not idx: return torch.empty(0, dtype=torch.long), 0.0, 0.0
    return torch.tensor(idx, dtype=torch.long, device=row_mass.device), covered, omitted

def _engram_q4_row_bytes(dim):
    """Wire size in bytes of one row-major q4 engram row of width ``dim``."""
    dim = int(dim)
    if dim <= 0:
        raise ValueError(f"Invalid engram dim: {dim}")
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    packed_bytes = (dim + 1) // 2
    return n_blocks * 2 + packed_bytes


def _engram_q4_encode_rows(rows_f32, chunk=4096):
    """Encode ``(n_rows, dim)`` float32 engram deltas into row-major q4 uint8 matrix.

    Wire contract shared with coordinator `_decode_engram_q4_rows`:
    Each row stores ``n_blocks`` little-endian float16 block scales (`<f2`, group size 128)
    followed by ``(dim + 1) // 2`` packed uint8 nibble bytes (low nibble = even col,
    high nibble = odd col, ``nibble = q + 8`` for ``q in [-7, +7]``).
    """
    t = rows_f32 if isinstance(rows_f32, torch.Tensor) else torch.as_tensor(rows_f32)
    if t.ndim != 2:
        raise ValueError(f"Expected 2D tensor, got shape {tuple(t.shape)}")
    n_rows, dim = int(t.shape[0]), int(t.shape[1])
    row_bytes = _engram_q4_row_bytes(dim)
    if n_rows == 0:
        return np.empty((0, row_bytes), dtype=np.uint8)
    n_blocks = (dim + ENGRAM_Q4_BLOCK - 1) // ENGRAM_Q4_BLOCK
    pad_dim = n_blocks * ENGRAM_Q4_BLOCK
    scale_len = n_blocks * 2
    out = np.empty((n_rows, row_bytes), dtype=np.uint8)
    for start in range(0, n_rows, chunk):
        end = min(n_rows, start + chunk)
        blk = t[start:end].detach().to(device="cpu", dtype=torch.float32)
        m = end - start
        if pad_dim > dim:
            padded = torch.zeros((m, pad_dim), dtype=torch.float32)
            padded[:, :dim] = blk
        else:
            padded = blk
        grouped = padded.view(m, n_blocks, ENGRAM_Q4_BLOCK)
        max_abs = grouped.abs().amax(dim=2)
        scales_f16 = (max_abs / float(ENGRAM_Q4_LEVELS)).clamp(max=65504.0).to(torch.float16)
        scales_eff = scales_f16.float()
        inv = torch.where(scales_eff > 0.0, 1.0 / scales_eff.clamp_min(1e-30), torch.zeros_like(scales_eff))
        if dim == pad_dim:
            q = torch.round(grouped * inv.unsqueeze(2)).clamp(-ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS).view(m, dim)
        else:
            inv_col = inv.repeat_interleave(ENGRAM_Q4_BLOCK, dim=1)[:, :dim]
            q = torch.round(blk * inv_col).clamp(-ENGRAM_Q4_LEVELS, ENGRAM_Q4_LEVELS)
        u = (q.to(torch.int16) + 8).to(torch.uint8)
        if dim % 2 == 1:
            u_pad = torch.full((m, dim + 1), 8, dtype=torch.uint8)
            u_pad[:, :dim] = u
            u = u_pad
        packed = (u[:, 0::2] | (u[:, 1::2] << 4)).numpy()
        scale_bytes = scales_f16.numpy().astype("<f2", copy=False).view(np.uint8).reshape(m, scale_len)
        out[start:end, :scale_len] = scale_bytes
        out[start:end, scale_len:] = packed
    return out
