"""Pinned GPT and local Muon + AdamW training for the first CUDA profile."""

import hashlib
import json
import math
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torchao
from safetensors import SafetensorError, safe_open
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from . import nvfp4
from .contracts import CODEC, PROFILE, Task


class Weight(nn.Module):
    def __init__(self, rows, columns):
        super().__init__()
        self.w = nn.Parameter(torch.empty(rows, columns))


class Linear(Weight):
    def __init__(self, width_in, width_out):
        super().__init__(width_out, width_in)
        self.bias = nn.Parameter(torch.empty(width_out))

    def forward(self, x):
        return F.linear(x, self.w, self.bias)


class Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.a = nn.LayerNorm(width)
        self.b = nn.LayerNorm(width)
        self.qkv = Linear(width, 3 * width)
        self.out = Linear(width, width)
        self.up = Linear(width, 3 * width)
        self.down = Linear(3 * width, width)

    def forward(self, x):
        batch, length, width = x.shape
        qkv = self.qkv(self.a(x)).reshape(batch, length, 3, self.heads, width // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind()
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.out(attention.transpose(1, 2).reshape_as(x))
        return x + self.down(F.gelu(self.up(self.b(x))))


class GPT(nn.Module):
    def __init__(self, width, layers, heads, vocab_size, sequence_length):
        super().__init__()
        self.token = Weight(vocab_size, width)
        self.pos = Weight(sequence_length, width)
        self.blocks = nn.Sequential(*(Block(width, heads) for _ in range(layers)), nn.LayerNorm(width))

    def forward(self, x):
        weight = self.token.w
        hidden = self.blocks(F.embedding(x[:, :-1], weight) + self.pos.w)
        return F.cross_entropy(F.linear(hidden, weight).flatten(0, 1), x[:, 1:].flatten())


def parameter_layout(model):
    layout = [[name, list(parameter.shape)] for name, parameter in model.named_parameters()]
    return hashlib.sha256(json.dumps(layout, separators=(",", ":")).encode("ascii")).hexdigest()


def _load_model(task, parent_path):
    with safe_open(parent_path, framework="pt", device="cpu") as parent:
        names = set(parent.keys())
        if len(names) != 12 * task.layers + 4:
            raise ValueError("checkpoint tensor count does not match the assigned architecture")
        with torch.device("meta"):
            model = GPT(task.width, task.layers, task.heads, task.vocab_size, task.sequence_length)
        parameters = dict(model.named_parameters())
        if names != parameters.keys() or parameter_layout(model) != task.layout_sha256:
            raise ValueError("checkpoint parameter layout does not match the assigned model")
        weights = {name: parent.get_tensor(name) for name in parameters}
    for name, parameter in parameters.items():
        weight = weights[name]
        if weight.dtype != torch.float32 or weight.shape != parameter.shape:
            raise ValueError(f"checkpoint tensor {name} must be FP32 and match the assigned shape")
    model.load_state_dict(weights, assign=True)
    return model, weights


def _batch(tokens, offset, task, device):
    end = offset + task.microbatch_size * task.sequence_length + 1
    indices = np.lib.stride_tricks.sliding_window_view(
        tokens[offset:end], task.sequence_length + 1
    )[::task.sequence_length]
    if indices.min() < 0 or indices.max() >= task.vocab_size:
        raise ValueError("token ID outside the assigned vocabulary")
    return torch.from_numpy(indices.astype(np.int64)).to(device)


class CudaTrainingEngine:
    def __init__(self, device_index: int):
        if not torch.cuda.is_available() or not 0 <= device_index < torch.cuda.device_count():
            raise ValueError(f"CUDA device {device_index} is unavailable")
        self.device = torch.device("cuda", device_index)
        torch.set_float32_matmul_precision("highest")

    def capabilities(self):
        with torch.cuda.device(self.device):
            precision = ["fp32", "bf16"] if torch.cuda.is_bf16_supported(including_emulation=False) else ["fp32"]
        properties = torch.cuda.get_device_properties(self.device)
        return {
            "profiles": [PROFILE], "codecs": [CODEC], "precisions": precision,
            "backend": "cuda", "device": properties.name,
            "compute_capability": f"{properties.major}.{properties.minor}",
            "memory_bytes": properties.total_memory, "torch_version": str(torch.__version__),
            "cuda_version": torch.version.cuda, "torchao_version": torchao.__version__,
        }

    def train(self, task: Task, parent: Path, tokens: Path, report: Callable[[int], None]) -> bytes:
        if task.precision not in self.capabilities()["precisions"]:
            raise ValueError(f"assigned precision {task.precision} is unavailable on this GPU")
        torch.manual_seed(task.seed)
        try:
            model, weights = _load_model(task, parent)
        except SafetensorError as exc:
            raise ValueError(f"invalid safetensors checkpoint: {exc}") from exc
        model.to(self.device)
        matrices = [module.w for module in model.modules() if isinstance(module, Linear)]
        matrix_ids = {id(parameter) for parameter in matrices}
        parameters = list(model.parameters())
        others = [parameter for parameter in parameters if id(parameter) not in matrix_ids]
        muon = torch.optim.Muon(matrices, lr=task.muon_lr, weight_decay=0.01)
        adamw = torch.optim.AdamW(others, lr=task.adamw_lr, betas=(0.9, 0.95), weight_decay=0.01)
        dataset = np.memmap(tokens, mode="r", dtype="<i4")
        offset = task.token_offset
        report(0)
        for step in range(task.steps):
            schedule_step = task.schedule_step + step
            multiplier = min((schedule_step + 1) / max(1, task.warmup_steps), 1.0)
            multiplier *= 0.55 + 0.45 * math.cos(math.pi * schedule_step / task.schedule_steps)
            for optimizer, peak in ((muon, task.muon_lr), (adamw, task.adamw_lr)):
                optimizer.param_groups[0]["lr"] = peak * multiplier
                optimizer.zero_grad(set_to_none=True)
            for _ in range(task.accumulation):
                batch = _batch(dataset, offset, task, self.device)
                offset += task.microbatch_size * task.sequence_length
                with sdpa_kernel(SDPBackend.MATH), torch.autocast(
                    "cuda", dtype=torch.bfloat16, enabled=task.precision == "bf16"
                ):
                    loss = model(batch)
                (loss / task.accumulation).backward()
            nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
            muon.step()
            adamw.step()
            report(step + 1)
        with torch.no_grad():
            counts = [sum(p.numel() for p in parameters if p.ndim == rank) for rank in (1, 2)]
            deltas = [torch.empty(count, device=self.device, dtype=torch.float32) for count in counts]
            offsets = [0, 0]
            for name, parameter in model.named_parameters():
                group = parameter.ndim - 1
                offset = offsets[group]
                end = offset + parameter.numel()
                part = deltas[group][offset:end].view_as(parameter)
                part.copy_(parameter).sub_(weights[name].to(self.device))
                offsets[group] = end
            vectors, matrices = deltas
            return nvfp4.pack_update(matrices, vectors, task.precision)
