# Standalone child process. Set the requested environment before importing torch.
import json
import os
import sys


def main():
    cfg = {}
    try:
        cfg = json.loads(sys.argv[1])
    except Exception:
        pass
    for k, v in (cfg.get("env") or {}).items():
        os.environ[k] = v
    out = {"available": {"cpu": True}, "gpus": [], "preferred": "cpu",
           "bnb": False, "bnb8": False, "bf16": False, "cc": "", "warmed": False,
           "torch": "", "hip": "", "error": None}
    usable = []
    try:
        import torch
        out["torch"] = str(getattr(torch, "__version__", ""))
        hip = bool(getattr(torch.version, "hip", None))
        out["hip"] = str(getattr(torch.version, "hip", "") or "")
        try:
            cuda_ok = bool(torch.cuda.is_available())
        except Exception:
            cuda_ok = False
        out["available"]["cuda"] = bool(cuda_ok and not hip)
        out["available"]["rocm"] = bool(cuda_ok and hip)
        try:
            out["available"]["mps"] = bool(hasattr(torch.backends, "mps")
                                           and torch.backends.mps.is_available())
        except Exception:
            out["available"]["mps"] = False
        try:
            out["available"]["xpu"] = bool(hasattr(torch, "xpu") and torch.xpu.is_available())
        except Exception:
            out["available"]["xpu"] = False
        try:
            import torch_directml
            out["available"]["directml"] = bool(torch_directml.is_available())
        except Exception:
            out["available"]["directml"] = False
        for b in ("cuda", "rocm", "mps", "xpu", "directml", "cpu"):
            if out["available"].get(b):
                out["preferred"] = b
                break
        if cuda_ok:
            try:
                arch = [str(a) for a in torch.cuda.get_arch_list()]
            except Exception:
                arch = []
            try:
                n = int(torch.cuda.device_count())
            except Exception:
                n = 0
            for i in range(n):
                try:
                    p = torch.cuda.get_device_properties(i)
                    need, ok = "rocm", True
                    if hip:
                        # Same rule as _rocm_arch_supported(): ROCm can segfault on a chip the build lacks.
                        gfx = str(getattr(p, "gcnArchName", "") or "").split(":")[0].strip().lower()
                        have = [a.split(":")[0].strip().lower() for a in arch if a.strip()]
                        need = gfx or "rocm"
                        ok = (not gfx) or (not have) or any(a.endswith("-generic") for a in have) or (gfx in have)
                    else:
                        mj, mn = torch.cuda.get_device_capability(i)
                        need = "sm_%d%d" % (mj, mn)
                        ok = ((not arch) or (need in arch) or (need + "a" in arch)
                              or any(a.startswith("sm_%d" % mj) and a[3:].isdigit() for a in arch)
                              or any(a.startswith("compute_%d" % mj) and a[8:].isdigit() for a in arch))
                    out["gpus"].append({"idx": i, "name": str(p.name),
                                        "vram_gb": round(int(p.total_memory) / (1024 ** 3), 1),
                                        "arch_ok": bool(ok), "arch_needed": need})
                except Exception:
                    pass
            usable = [g["idx"] for g in out["gpus"] if g["arch_ok"]]
            if hip and not usable and out["preferred"] == "rocm":
                out["preferred"] = next(b for b in ("mps", "xpu", "directml", "cpu") if out["available"].get(b))
            try:
                out["bf16"] = bool(torch.cuda.is_bf16_supported())
            except Exception:
                pass
            if not hip and out["gpus"]:
                try:
                    mj, mn = torch.cuda.get_device_capability(0)
                    out["cc"] = "sm_%d%d" % (mj, mn)
                except Exception:
                    pass
        if cfg.get("bnb") and (out["available"]["cuda"] or (out["available"]["rocm"] and usable)):
            try:
                import bitsandbytes as bnb
                out["bnb"] = True
                if hasattr(bnb, "optim") and hasattr(bnb.optim, "AdamW8bit") and cuda_ok:
                    p = torch.nn.Parameter(torch.ones(8, device="cuda:%d" % usable[0] if hip else "cuda"))
                    before = p.detach().clone()
                    o = bnb.optim.AdamW8bit([p], lr=0.1)
                    p.grad = torch.ones_like(p)
                    o.step()
                    out["bnb8"] = bool(not torch.allclose(before, p.detach()))
            except Exception:
                out["bnb"] = False
        if cfg.get("warm") and cuda_ok:
            try:
                idx = int(cfg.get("gpu") or 0)
                if idx >= max(1, len(out["gpus"])):
                    idx = 0
                if hip and idx not in usable:
                    idx = usable[0] if usable else None
                if idx is None:
                    raise RuntimeError("no GPU this build has code for")
                with torch.cuda.device(idx):
                    a = torch.zeros(64, 64, device="cuda")
                    for _ in range(3):
                        a = (a @ a) * 0.0 + 1.0
                    float(a.sum().item())
                    del a
                torch.cuda.empty_cache()
                out["warmed"] = True
            except Exception:
                out["warmed"] = False
    except Exception as exc:
        out["error"] = "%s: %s" % (type(exc).__name__, exc)
    sys.stdout.write("@@HW@@" + json.dumps(out) + "\n")
    sys.stdout.flush()


if __name__ == "__main__":
    main()
