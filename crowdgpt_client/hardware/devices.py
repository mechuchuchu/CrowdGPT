"""Device identifiers, GPU lists and ROCm compatibility."""

import hashlib

# Inline in client.py below this line.
def _rocm_arch_supported(gfx, archs):
    """Whether a ROCm build of PyTorch has code for the chip whose gcnArchName is `gfx`
    (e.g. "gfx90c:xnack-"); `archs` is torch.cuda.get_arch_list(). Feature suffixes are
    ignored. An unknown chip or list, or a list with generic targets (gfx9-generic and
    the like, which cover several chips), does not block."""
    want = str(gfx or "").split(":")[0].strip().lower()
    have = [str(a).split(":")[0].strip().lower() for a in (archs or []) if str(a).strip()]
    if not want or not have or any(a.endswith("-generic") for a in have):
        return True
    return want in have


def _gpu_worker_id(base, key):
    """The install's id plus 8 hex of sha256(id|key): 25 characters for the usual 16-character id, never over the
    coordinator's 32-character [A-Za-z0-9_-] limit (a longer id is cut first, so the suffix always survives)."""
    return f"{base[:23]}-{hashlib.sha256(f'{base}|{key}'.encode()).hexdigest()[:8]}"


def _parse_gpus_spec(spec):
    """Parse --gpus / CROWDGPT_GPUS value ('all' or comma-separated non-negative ints)."""
    raw = str(spec or "").strip()
    if not raw:
        raise ValueError("--gpus requires 'all' or comma-separated GPU indices (e.g. '0,1')")
    if raw.lower() == "all":
        return "all"
    out = []
    for part in raw.split(","):
        p = part.strip()
        if not p:
            raise ValueError(f"--gpus {spec!r}: empty device index")
        try:
            idx = int(p)
        except ValueError as err:
            raise ValueError(f"--gpus {spec!r}: {p!r} is not a GPU index") from err
        if idx < 0:
            raise ValueError(f"--gpus {spec!r}: GPU indices must be 0 or more")
        if idx not in out:
            out.append(idx)
    if not out:
        raise ValueError("--gpus requires at least one GPU index")
    return out
