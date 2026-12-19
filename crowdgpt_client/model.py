"""Transformer registration, execution and flat parameter loading."""

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


# Inline in client.py below this line.
def precompute_freqs(dim, sl, dev):
    inv = 1.0 / (10000.0 ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    f = torch.einsum("i,j->ij", torch.arange(sl, dtype=torch.float32), inv)
    e = torch.cat((f, f), -1)
    return e.cos()[None, None, :, :].to(dev), e.sin()[None, None, :, :].to(dev)


def _streamed_block_params(block, dev, dtype):
    if dtype is not None:
        return {
            n: (p.to(dev, dtype=dtype) if p.dim() > 1 else p.to(dev)) for n, p in block.named_parameters()
        }
    return {n: p.to(dev) for n, p in block.named_parameters()}


def _streamed_block(block, dev, dtype, x, cos, sin, use_chunked):
    params = _streamed_block_params(block, dev, dtype)
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))
    return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))


def _streamed_block_cached(block, params, dev, dtype, x, cos, sin, use_chunked):
    if dtype is not None:
        with torch.autocast(device_type=dev.type, dtype=dtype):
            return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))
    return torch.func.functional_call(block, params, (x, cos, sin, use_chunked))


class SotaGPTCore(nn.Module):
    """Build modules in wire order. The client chooses factories and placement."""

    def __init__(
        self,
        *,
        vocab_size,
        dim,
        n_layers,
        head_dim,
        max_seq_len,
        tie_weights,
        make_block,
        make_engram,
        device,
        gpu_layers=0,
        head_on_gpu=False,
        engram_on_gpu=False,
    ):
        super().__init__()
        self.main_device = device
        self.cpu_device = torch.device("cpu")
        self.gpu_layer_set = set(range(gpu_layers))
        self.head_on_gpu = head_on_gpu
        self.engram_device = device if engram_on_gpu else self.cpu_device
        self.wte = nn.Embedding(vocab_size, dim)
        self.engram = make_engram(self.engram_device)
        self.blocks = nn.ModuleList([make_block() for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        if tie_weights:
            self.wte.weight = self.lm_head.weight
        cm_main, sm_main = precompute_freqs(head_dim, max_seq_len, device)
        self.register_buffer("freqs_cos_main", cm_main)
        self.register_buffer("freqs_sin_main", sm_main)
        cm_cpu, sm_cpu = precompute_freqs(head_dim, max_seq_len, self.cpu_device)
        self.register_buffer("freqs_cos_cpu", cm_cpu)
        self.register_buffer("freqs_sin_cpu", sm_cpu)
        for i, block in enumerate(self.blocks):
            block.to(device if i in self.gpu_layer_set else self.cpu_device)
        self._place_head()
        self.engram.table.to(self.engram_device)

    def _place_head(self):
        head_dev = self.main_device if self.head_on_gpu else self.cpu_device
        self.wte.to(head_dev)
        self.lm_head.to(head_dev)
        self.ln_f.to(self.main_device)

    def head_weight(self, dtype=None):
        w = self.lm_head.weight
        if w.device != self.main_device:
            return w.to(self.main_device, dtype=dtype) if dtype is not None else w.to(self.main_device)
        if dtype is not None and w.dtype != dtype:
            return w.to(dtype)
        return w

    def embed(self, idx, head_w=None, *, engram_active=True, sparse_device=None):
        """Token (+ engram) embedding. Split out so a paradigm can run the trunk in pieces."""
        dev = self.main_device
        wdev = self.wte.weight.device
        # Only reuse the on-device head copy when it carries the weight's own dtype.
        # In a bf16 cohort head_w is a bf16 cast of the tied weight, so embedding
        # from it rounds the ids and sends the embedding gradient back through a
        # bf16 cast, while a GPU-head peer embeds from the fp32 wte.weight. That
        # made pre-degraded (CPU-head) clients look like cross-check outliers.
        if (
            head_w is not None
            and not self.head_on_gpu
            and head_w.device == dev
            and head_w.dtype == self.wte.weight.dtype
        ):
            x = F.embedding(idx.to(dev), head_w)
            if x.dtype != torch.float32:
                x = x.float()
        else:
            sparse_input = (
                sparse_device is not None
                and dev == sparse_device
                and wdev.type == "cpu"
                and head_w is self.wte.weight
            )
            x = F.embedding(idx.to(wdev), self.wte.weight, sparse=sparse_input)
            if x.device != dev:
                x = x.to(dev)
        if engram_active:
            eng = self.engram(idx)
            if eng.dtype != x.dtype:
                eng = eng.to(x.dtype)
            x = x + eng
        return x

    def run_blocks(self, x, start=0, stop=None, use_chunked=True, use_ckpt=True, stream_dtype=None):
        """Blocks ``[start, stop)``. The SOLO/MOSAIC paradigms train a slice at a time."""
        dev = self.main_device
        stop = len(self.blocks) if stop is None else min(int(stop), len(self.blocks))
        if dev.type == "cpu":
            cos, sin = self.freqs_cos_cpu, self.freqs_sin_cpu
        else:
            cos, sin = self.freqs_cos_main, self.freqs_sin_main
        for i in range(max(0, int(start)), stop):
            block = self.blocks[i]
            if dev.type == "cpu" or i in self.gpu_layer_set:
                if use_ckpt:
                    x = checkpoint(
                        block, x, cos, sin, use_chunked, use_reentrant=False, preserve_rng_state=False
                    )
                else:
                    x = block(x, cos, sin, use_chunked)
            else:
                if getattr(self, "cache_streamed_params", False):
                    params = _streamed_block_params(block, dev, stream_dtype)
                    x = checkpoint(
                        _streamed_block_cached,
                        block,
                        params,
                        dev,
                        stream_dtype,
                        x,
                        cos,
                        sin,
                        use_chunked,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
                else:
                    x = checkpoint(
                        _streamed_block,
                        block,
                        dev,
                        stream_dtype,
                        x,
                        cos,
                        sin,
                        use_chunked,
                        use_reentrant=False,
                        preserve_rng_state=False,
                    )
        return x

    def forward_features(self, idx, use_chunked=True, use_ckpt=True, stream_dtype=None, head_w=None):
        x = self.embed(idx, head_w=head_w)
        return self.ln_f(
            self.run_blocks(x, use_chunked=use_chunked, use_ckpt=use_ckpt, stream_dtype=stream_dtype)
        )

    def forward(self, idx, use_chunked=True, use_ckpt=True):
        return F.linear(self.forward_features(idx, use_chunked, use_ckpt), self.head_weight())

    def load_flat_weights(self, fw, include):
        ft = torch.from_numpy(fw) if not isinstance(fw, torch.Tensor) else fw
        o = 0
        for n, p in self.named_parameters():
            if include(n):
                s = 1
                for d in p.shape:
                    s *= int(d)
                src = ft[o : o + s].view(p.shape)
                if p.device.type == "privateuseone":
                    src = src.to(device="cpu", dtype=p.dtype).contiguous()
                    src = src.to(device=p.device)
                elif p.device.type != "cpu":
                    src = src.to(device=p.device, dtype=p.dtype)
                # copy_ converts directly into an existing CPU parameter. A separate
                # FP32 conversion of the tied vocabulary weight costs ~889 MiB here.
                p.data.copy_(src)
                o += s
