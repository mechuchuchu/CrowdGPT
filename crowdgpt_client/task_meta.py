"""Coordinator task metadata and cohort defaults."""

import math

# Inline in client.py below this line.
DEFAULT_CLIENT_LR = 1e-4
MAX_TARGET_LR = 1e-2
MAX_TARGET_WARMUP_STEPS = 32

def _parse_target_warmup_steps(md, default=0, emit=None):
    """Parse and validate `crossCheck.targetWarmupSteps` from task metadata.

    Returns `(warmup_steps, from_server)`. Missing (legacy coordinator) or invalid
    values fall back cleanly to `(default, False)`.
    """
    cc_cfg = (md or {}).get("crossCheck") or {}
    raw = cc_cfg.get("targetWarmupSteps")
    if raw is None:
        return int(default), False
    if isinstance(raw, bool):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    try:
        if isinstance(raw, float) and (not math.isfinite(raw) or not raw.is_integer()):
            raise ValueError("non-integer")
        val = int(raw)
    except (TypeError, ValueError):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    if val < 0 or val > MAX_TARGET_WARMUP_STEPS:
        if emit is not None:
            emit('log', f"[COHORT] ignoring out-of-range targetWarmupSteps={raw!r} — using {default}")
        return int(default), False
    return val, True

def _parse_target_lr(md, default=DEFAULT_CLIENT_LR, emit=None):
    """Parse and validate `crossCheck.targetLr` from task metadata.

    Returns `(lr, from_server)`. Missing (legacy coordinator) or out-of-range
    values fall back cleanly to `(default, False)`.
    """
    cc_cfg = (md or {}).get("crossCheck") or {}
    raw = cc_cfg.get("targetLr")
    if raw is None:
        return float(default), False
    if isinstance(raw, bool):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetLr={raw!r} — using {default:g}")
        return float(default), False
    try:
        val = float(raw)
    except (TypeError, ValueError):
        if emit is not None:
            emit('log', f"[COHORT] ignoring invalid targetLr={raw!r} — using {default:g}")
        return float(default), False
    if not math.isfinite(val) or val <= 0.0 or val > MAX_TARGET_LR:
        if emit is not None:
            emit('log', f"[COHORT] ignoring out-of-range targetLr={raw!r} — using {default:g}")
        return float(default), False
    return val, True

def parse_task_meta(md, emit, *, max_seq_len, server_codec):
    """Update the caller's codec preferences and return the legacy ten task fields."""
    tid = md.get("taskId"); gs = md.get("globalStep"); sl = max_seq_len; cc_cfg = md.get("crossCheck") or {}
    # The coordinator's codec instruction, recorded before the cohort checks below so it
    # applies even in a solo/power pool. It is what makes 100 volunteers go sparse without a
    # per-machine env var; `_effective_codec()` still lets a local CROWDGPT_DELTA_CODEC win.
    _srv_codec = str(cc_cfg.get("targetDeltaCodec") or "").strip().lower() or None
    _srv_engram_codec = str(cc_cfg.get("targetEngramCodec") or "").strip().lower() or None
    if (_srv_codec != server_codec.get("codec")
            or cc_cfg.get("targetSparseFrac") != server_codec.get("frac")
            or _srv_engram_codec != server_codec.get("engram_codec")):
        server_codec["codec"] = _srv_codec
        server_codec["frac"] = cc_cfg.get("targetSparseFrac")
        server_codec["engram_codec"] = _srv_engram_codec
        if _srv_codec or _srv_engram_codec:
            emit('log', f"[CODEC] server asks for {_srv_codec or 'default'}"
                        + (f" at {cc_cfg.get('targetSparseFrac'):.1%}" if cc_cfg.get("targetSparseFrac") else "")
                        + (f", engram {_srv_engram_codec}" if _srv_engram_codec else ""))
    cohort_mode = bool(cc_cfg.get("enabled", False))
    cc_seed = cc_cfg.get("targetSeed") if cohort_mode else None
    cc_steps = cc_cfg.get("targetLocalSteps") if cohort_mode else None
    cc_bs = cc_cfg.get("targetBatchSize") if cohort_mode else None
    cc_accum = cc_cfg.get("targetAccumSteps") if cohort_mode else None
    cc_autocast = cc_cfg.get("targetAutocast") if cohort_mode else None
    cc_optim = (cc_cfg.get("targetOptimizer") if cohort_mode else None) or "any"
    if cohort_mode and (cc_seed is None or cc_steps is None or cc_bs is None or cc_accum is None or cc_autocast is None):
        emit('log', "⚠️ Cross-check metadata incomplete; disabling cohort mode for this round")
        cohort_mode = False; cc_seed = cc_steps = cc_bs = cc_accum = cc_autocast = None
    _cc_lr, _cc_lr_from_srv = _parse_target_lr(md, emit=None)
    _cc_warmup, _ = _parse_target_warmup_steps(md, emit=None)
    if cohort_mode: emit('log', f"[COHORT] ENABLED: seed={cc_seed} steps={cc_steps} bs_target={cc_bs} accum={cc_accum} autocast={cc_autocast} optim={cc_optim} lr={_cc_lr:g} warmup={_cc_warmup}")
    else: emit('log', "[COHORT] disabled (server will use Krum for this shard)")
    return tid, gs, sl, cohort_mode, cc_seed, cc_steps, cc_bs, cc_accum, cc_autocast, cc_optim
