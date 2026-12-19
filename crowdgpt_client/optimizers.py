"""Host AdamW, composite optimizer state and sparse Engram moments."""
import torch

# Inline in client.py below this line.
class _OffloadAdamW:
    """AdamW for GPU-resident parameters with the optimizer state in host RAM (rung 0).

    Grads accumulate and are clipped on the GPU exactly as before. step() copies them into
    (pinned) host buffers, runs torch.optim.AdamW on fp32 host master copies and copies the
    updated weights back. Same hyperparameters and update rule as the on-device AdamW; only the
    VRAM cost changes (weights + grads on the GPU, 8 instead of 16 bytes per parameter).
    """
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.95), weight_decay=0.01):
        raw = list(params)
        self.pinned = True
        self.params, self.host, self._gbuf = [], [], []
        self._by_id = {}
        host_groups = []
        if raw and isinstance(raw[0], dict):
            for grp in raw:
                h_params = []
                for p in grp["params"]:
                    h = self._host_like(p.detach().to("cpu", dtype=torch.float32, copy=True))
                    g = self._host_like(torch.zeros_like(h))
                    h.requires_grad_(True)
                    self._by_id[id(p)] = len(self.params)
                    self.params.append(p); self.host.append(h); self._gbuf.append(g)
                    h_params.append(h)
                if h_params:
                    host_groups.append({**grp, "params": h_params})
        else:
            for p in raw:
                h = self._host_like(p.detach().to("cpu", dtype=torch.float32, copy=True))
                g = self._host_like(torch.zeros_like(h))
                h.requires_grad_(True)
                self._by_id[id(p)] = len(self.params)
                self.params.append(p); self.host.append(h); self._gbuf.append(g)
            host_groups = self.host
        self.device = self.params[0].device if self.params else None
        self.opt = torch.optim.AdamW(host_groups, lr=lr, betas=betas, weight_decay=weight_decay)
        self.param_groups = self.opt.param_groups

    @torch.no_grad()
    def sync_param(self, param):
        """Copy an in-place GPU parameter mutation (e.g. `_wte_project_step`) back to the host master."""
        idx = self._by_id.get(id(param))
        if idx is not None:
            self.host[idx].copy_(param.detach().to("cpu", dtype=torch.float32))

    def _host_like(self, t):
        if not self.pinned: return t
        try: return t.pin_memory()
        except RuntimeError:
            self.pinned = False   # page-locked RAM refused: plain RAM works, copies are just slower
            return t

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if set_to_none: p.grad = None
            elif p.grad is not None: p.grad.zero_()

    @torch.no_grad()
    def step(self):
        for p, h, g in zip(self.params, self.host, self._gbuf):
            # A param without a grad is skipped by AdamW, as on the device.
            if p.grad is None: h.grad = None
            else: g.copy_(p.grad, non_blocking=True); h.grad = g
        if self.device is not None: torch.cuda.synchronize(self.device)
        self.opt.step()
        for p, h in zip(self.params, self.host):
            p.copy_(h, non_blocking=True)
        if self.device is not None: torch.cuda.synchronize(self.device)

    def state_dict(self): return self.opt.state_dict()

    @torch.no_grad()
    def load_state_dict(self, state):
        for p, h in zip(self.params, self.host): h.copy_(p.detach().to("cpu", dtype=torch.float32))
        self.opt.load_state_dict(state)

class _MultiOpt:
    def __init__(self, opts): self.opts = [o for o in opts if o is not None]
    def zero_grad(self, set_to_none=True):
        for o in self.opts: o.zero_grad(set_to_none=set_to_none)
    def step(self):
        for o in self.opts: o.step()
    def sync_param(self, param):
        for o in self.opts:
            if hasattr(o, "sync_param"): o.sync_param(param)

    # Optimizer.load_state_dict maps state to parameters by position and checks only the
    # group sizes, so record each child's type and parameter shapes and refuse a change.
    def _layout(self):
        return [(type(o).__qualname__, [tuple(p.shape) for g in o.param_groups for p in g["params"]])
                for o in self.opts]
    def state_dict(self): return {"layout": self._layout(), "optimizers": [o.state_dict() for o in self.opts]}
    def check_state_dict(self, state):
        saved, now = state["layout"], self._layout()
        if saved != now:
            count = lambda layout: [(kind, len(shapes)) for kind, shapes in layout]
            raise ValueError(f"optimizer layout changed: saved {count(saved)}, now {count(now)}")
        if len(state["optimizers"]) != len(now):
            raise ValueError(f"checkpoint has optimizer state for {len(state['optimizers'])} of {len(now)} optimizers")
    def load_state_dict(self, state):
        self.check_state_dict(state)
        for o, s in zip(self.opts, state["optimizers"]): o.load_state_dict(s)

class _EngramAdam:
    """Adam for the sparse engram table, with state only for the rows it has touched.

    torch.optim.SparseAdam allocates two dense float32 tensors the size of the table on its
    first step (`exp_avg`, `exp_avg_sq`): 2 x 1.4 GB for 227,865 x 1536. A task touches
    about 10% of the rows, and the optimizer is rebuilt for every task, so that is 2.8 GB
    of resident memory per task for the 280 MB of state any row will ever read.

    The update and the step counter are the same as SparseAdam's; the moments are kept in a
    compact (rows_seen, dim) buffer plus a row -> slot array, so the footprint follows the
    work instead of the size of the n-gram vocabulary. Rows never touched have m = v = 0,
    and Adam on a zero gradient leaves the parameter unchanged, so storing only touched
    rows is exact, not an approximation.
    """
    def __init__(self, params, lr=1e-4, betas=(0.9, 0.999), eps=1e-8, *, row_budget=None):
        self.row_budget = row_budget
        self.params = list(params)
        self.lr, self.betas, self.eps = float(lr), betas, float(eps)
        self.t = 0
        self.n = 0
        self.slot_of_row = None
        self.m = None
        self.v = None

    def zero_grad(self, set_to_none=True):
        for p in self.params:
            if set_to_none or p.grad is None:
                p.grad = None
            elif p.grad.is_sparse:
                p.grad._values().zero_()
            else:
                p.grad.zero_()

    def _ensure_capacity(self, need, dim, device, max_rows=None):
        limit = int(max_rows) if max_rows is not None else None
        if self.m is None:
            cap = max(need, 1024)
            if limit is not None:
                cap = min(limit, cap)
            self.m = torch.zeros((cap, dim), dtype=torch.float32, device=device)
            self.v = torch.zeros((cap, dim), dtype=torch.float32, device=device)
            return
        if need <= self.m.shape[0]:
            return
        cap = max(need, int(self.m.shape[0]) * 2)
        if limit is not None:
            cap = min(limit, cap)
        m = torch.zeros((cap, dim), dtype=torch.float32, device=device)
        v = torch.zeros((cap, dim), dtype=torch.float32, device=device)
        m[:self.n] = self.m[:self.n]
        v[:self.n] = self.v[:self.n]
        self.m, self.v = m, v

    @torch.no_grad()
    def step(self):
        if getattr(self, "_mx250_page_mode", False):
            from mx250_engram_pages import step
            return step(self)
        b1, b2 = self.betas
        self.t += 1
        bc1, bc2 = 1.0 - b1 ** self.t, 1.0 - b2 ** self.t
        lr = self.lr / bc1
        for p in self.params:
            g = p.grad
            if g is None:
                continue
            if not g.is_sparse:
                raise RuntimeError("engram optimizer got a dense gradient; the table must stay sparse=True")
            g = g.coalesce()
            rows = g.indices().reshape(-1)
            if rows.numel() == 0:
                continue
            vals = g.values().to(torch.float32)
            dev = p.device
            if self.slot_of_row is None or self.slot_of_row.numel() != p.shape[0]:
                self.slot_of_row = torch.full((p.shape[0],), -1, dtype=torch.int64, device=dev)
            slots = self.slot_of_row[rows]
            fresh = slots < 0
            if bool(fresh.any()):
                new_rows = rows[fresh]
                start, count = self.n, int(new_rows.numel())
                self._ensure_capacity(start + count, p.shape[1], dev, max_rows=p.shape[0])
                self.slot_of_row[new_rows] = torch.arange(start, start + count, dtype=torch.int64, device=dev)
                self.n = start + count
                slots = self.slot_of_row[rows]
            # Coalesced rows are unique. Tiles update disjoint rows with the same step count.
            block_rows = self.row_budget(p, len(rows)) if self.row_budget is not None else len(rows)
            for start in range(0, len(rows), block_rows):
                pick = slice(start, start + block_rows)
                batch_slots, batch_rows, batch_vals = slots[pick], rows[pick], vals[pick]
                m = self.m[batch_slots]
                v = self.v[batch_slots]
                m.mul_(b1).add_(batch_vals, alpha=1.0 - b1)
                v.mul_(b2).addcmul_(batch_vals, batch_vals, value=1.0 - b2)
                self.m[batch_slots] = m
                self.v[batch_slots] = v
                denom = (v / bc2).sqrt_().add_(self.eps)
                p.data.index_copy_(0, batch_rows, (p.data[batch_rows] - (m / denom) * lr).to(p.dtype))

    def state_dict(self):
        pages = getattr(self, "_engram_pages", None)
        m, v = pages.state(self.n) if pages is not None else (self.m, self.v)
        return {"t": self.t, "n": self.n, "slot_of_row": self.slot_of_row,
                "exp_avg": m, "exp_avg_sq": v}

    def load_state_dict(self, sd):
        # A unit checkpoint written by the SparseAdam build has a torch optimizer dict here;
        # starting the moments over is harmless (they are per task anyway) and cheaper than
        # translating it.
        if not isinstance(sd, dict) or "t" not in sd:
            return
        dev = self.params[0].device if self.params else None
        self.t, self.n = int(sd["t"]), int(sd["n"])
        slot = sd.get("slot_of_row")
        m, v = sd.get("exp_avg"), sd.get("exp_avg_sq")
        if dev is not None:
            if isinstance(slot, torch.Tensor): slot = slot.to(dev)
            if isinstance(m, torch.Tensor): m = m.to(dev)
            if isinstance(v, torch.Tensor): v = v.to(dev)
        self._engram_pages = None
        self.slot_of_row, self.m, self.v = slot, m, v


def make_optimizers(model, *, base_lr, eng_lr, use_8bit, row_budget=None):
    """Keep per-device groups in parameter order for checkpoint compatibility."""
    ep = list(model.engram.parameters())
    # Exclude 1D parameters (LayerNorm weights/biases) and token embeddings (wte/lm_head)
    # from weight decay: decaying LayerNorm gains toward 0 and shrinking unseen vocab rows
    # destabilizes representation scale and amplifies embedding drift.
    groups = {}
    for n, p in model.named_parameters():
        if n.startswith('engram.'): continue
        no_decay = (p.dim() < 2) or n.endswith('wte.weight') or n.endswith('lm_head.weight')
        bucket = groups.setdefault(p.device.type, ([], []))
        bucket[1 if no_decay else 0].append(p)
    opts = []
    offload = bool(getattr(model, "optim_offload", False)) and not use_8bit
    for dev_type, (decay_ps, nodecay_ps) in groups.items():
        pgs = []
        if decay_ps: pgs.append({"params": decay_ps, "weight_decay": 0.01})
        if nodecay_ps: pgs.append({"params": nodecay_ps, "weight_decay": 0.0})
        if not pgs: continue
        o = None
        if dev_type == 'cuda' and offload:
            o = _OffloadAdamW(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
        elif dev_type == 'cuda' and use_8bit:
            try:
                import bitsandbytes as bnb
                o = bnb.optim.AdamW8bit(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01)
            except Exception: o = None
        if o is None: o = torch.optim.AdamW(pgs, lr=base_lr, betas=(0.9, 0.95), weight_decay=0.01, **({} if dev_type in ('cpu', 'cuda') else {"foreach": False}))
        opts.append(o)
    ob = _MultiOpt(opts)
    try: oe = _EngramAdam(ep, lr=eng_lr, row_budget=row_budget)
    except Exception: oe = torch.optim.AdamW(ep, lr=eng_lr, weight_decay=0.0)
    return ob, oe
