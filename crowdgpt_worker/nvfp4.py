"""Research NVFP4 packing and mixed-precision MuLoCo update packets."""

import math
import struct

import numpy as np
import torch
from torch.nn.functional import pad
from torchao.prototype.mx_formats.nvfp4_tensor import NVFP4Tensor


BLOCK_SIZE = 16
HEADER = struct.Struct("<If")
VECTOR_FORMATS = {
    "fp32": (torch.float32, torch.float32, np.dtype("<f4")),
    "bf16": (torch.bfloat16, torch.int16, np.dtype("<i2")),
}


@torch.no_grad()
def pack(delta):
    count = delta.numel()
    if not 0 < count <= 0xffffffff or not torch.isfinite(delta).all().item():
        raise ValueError("NVFP4 requires a nonempty finite vector of at most 2^32-1 values")
    values = pad(delta, (0, -count % BLOCK_SIZE)).view(-1, BLOCK_SIZE)
    scale = values.abs().amax().clamp_min(1e-20) / (448 * 6)
    quantized = NVFP4Tensor.to_nvfp4(values, per_tensor_scale=scale)
    codes = quantized.qdata.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    scales = quantized.scale.contiguous().view(torch.uint8).cpu().numpy().tobytes()
    return HEADER.pack(count, scale.item()) + codes + scales


@torch.no_grad()
def unpack(packet, count, device="cpu"):
    blocks = (count + BLOCK_SIZE - 1) // BLOCK_SIZE
    split = blocks * (BLOCK_SIZE // 2)
    if count <= 0 or len(packet) != HEADER.size + split + blocks:
        raise ValueError("NVFP4 packet length does not match the parameter layout")
    elements, scale = HEADER.unpack_from(packet)
    if elements != count or not math.isfinite(scale) or scale <= 0:
        raise ValueError("invalid NVFP4 packet header")
    raw = torch.frombuffer(bytearray(memoryview(packet)[HEADER.size:]), dtype=torch.uint8).to(device)
    codes = raw[:split].view(-1, BLOCK_SIZE // 2)
    scales = raw[split:].view(torch.float8_e4m3fn).view(-1, 1)
    quantized = NVFP4Tensor(codes, scales, BLOCK_SIZE, torch.float32,
                            torch.tensor(scale, device=device, dtype=torch.float32))
    delta = quantized.dequantize(torch.float32).flatten()[:count]
    if not torch.isfinite(delta).all().item():
        raise ValueError("NVFP4 packet decoded to nonfinite values")
    return delta


@torch.no_grad()
def pack_update(matrices, vectors, precision):
    """Encode the matrix and 1D deltas, each in declared parameter order."""
    dtype, storage, wire_dtype = VECTOR_FORMATS[precision]
    vectors = vectors.to(dtype).contiguous()
    if not torch.isfinite(vectors).all().item():
        raise ValueError("1D delta has nonfinite values in the assigned precision")
    raw_vectors = vectors.view(storage).cpu().numpy().astype(wire_dtype, copy=False).tobytes()
    return pack(matrices) + raw_vectors


@torch.no_grad()
def unpack_update(packet, shapes, precision, device="cpu"):
    """Decode a mixed packet into one FP32 vector in declared parameter order."""
    groups = [0, 0]
    layout = []
    for shape in shapes:
        if len(shape) not in (1, 2) or any(dimension <= 0 for dimension in shape):
            raise ValueError("mixed codec requires nonempty 1D or 2D parameter tensors")
        group = len(shape) - 1
        count = math.prod(shape)
        layout.append((group, groups[group], count))
        groups[group] += count
    vector_count, matrix_count = groups
    dtype, _, wire_dtype = VECTOR_FORMATS[precision]
    blocks = (matrix_count + BLOCK_SIZE - 1) // BLOCK_SIZE
    split = HEADER.size + blocks * (BLOCK_SIZE // 2 + 1)
    if len(packet) != split + vector_count * wire_dtype.itemsize:
        raise ValueError("mixed packet length does not match the parameter layout and precision")
    raw_vectors = np.frombuffer(memoryview(packet)[split:], dtype=wire_dtype)
    raw_vectors = raw_vectors.astype(wire_dtype.newbyteorder("="), copy=True)
    vectors = torch.from_numpy(raw_vectors).view(dtype).to(device=device, dtype=torch.float32)
    if not torch.isfinite(vectors).all().item():
        raise ValueError("1D delta decoded to nonfinite values")
    matrices = unpack(memoryview(packet)[:split], matrix_count, device)
    sections = (vectors, matrices)
    return torch.cat([sections[group][offset:offset + count] for group, offset, count in layout])
