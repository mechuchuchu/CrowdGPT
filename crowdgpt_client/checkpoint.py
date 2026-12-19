"""Task checkpoint serialization and restore with optimizer layout checks."""

import logging
import os
import re

import torch

from .optimizers import _MultiOpt

log = logging.getLogger(__name__)

# Inline in client.py below this line.
class UnitCheckpointStore:
    """Opt-in mid-unit resume: model + optimizer + counters every N steps.

    Off by default because a full state dict is ~1.4 GB. Enable with
    CROWDGPT_UNIT_CHECKPOINT_EVERY=<steps>; a checkpoint is keyed by task id and
    removed once the delta is handed to the uploader.
    """
    def __init__(self, task_id, every, state_dir):
        safe = re.sub(r"[^0-9A-Za-z_.-]", "_", str(task_id))[:120]
        self.path = state_dir / "unit_resume" / f"{safe}.pt"
        self.every = max(0, int(every))
        self._last = 0

    @property
    def enabled(self): return self.every > 0

    def load(self, model, optimizers):
        if not self.enabled or not self.path.exists(): return None
        applied = False
        try:
            state = torch.load(self.path, map_location="cpu", weights_only=False)
            model_state = state["model"]
            if isinstance(optimizers[0], _MultiOpt): optimizers[0].check_state_dict(state["optim_base"])
            applied = True   # a failure from here on can leave a partial restore, so the round must stop
            model.load_state_dict(model_state, strict=False)
            for opt, key in zip(optimizers, ("optim_base", "optim_engram")):
                opt.load_state_dict(state[key])
            return state.get("counters") or {}
        except Exception as e:
            self.clear()
            if applied: raise RuntimeError(f"Unit checkpoint application failed: {e}") from e
            log.warning(f"Unit checkpoint load failed ({e}); starting the unit over")
            return None

    def maybe_save(self, model, optimizers, *, micro_step, tt, loss_sum, loss_sq, loss_count, opt_steps=0):
        if not self.enabled or micro_step - self._last < self.every: return
        self._last = micro_step
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        try:
            torch.save({"schema": "ng-unit-1", "model": model.state_dict(),
                        "optim_base": optimizers[0].state_dict(),
                        "optim_engram": optimizers[1].state_dict(),
                        "counters": {"micro_step": int(micro_step), "tokens": int(tt),
                                     "loss_sum": float(loss_sum), "loss_sq": float(loss_sq),
                                     "loss_count": int(loss_count), "opt_steps": int(opt_steps)}},
                       tmp)
            os.replace(tmp, self.path)
        except Exception as e:
            log.warning(f"Unit checkpoint save failed: {e}")
            try: tmp.unlink()
            except OSError: pass

    def clear(self):
        try: self.path.unlink(missing_ok=True)
        except OSError as e: log.warning(f"Could not delete unit checkpoint {self.path}: {e}")
