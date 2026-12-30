#!/usr/bin/env python3
"""
Batched EXACT winner determination by a max-plus (tropical) sweep on the GPU.

The auction structure (ge_model.Model) is fixed; only the bids change.  The elimination order and
all index bookkeeping are therefore computed once (make_plan); a batch of B bid profiles shares
the same contraction and only adds a leading batch dimension.

One backward and one forward sweep give, for every variable v and every state s, the max-marginal
    M_v(s) = max over all other variables of the objective, given z_v = s.
From the max-marginals (no further optimisation needed):
    W*            = max_s M_v(s)                               (optimal welfare, same for every v)
    winner        : state 1 wins  <=>  M_v(1) > M_v(0)
    critical bid  : p_v = M_v(0) - (M_v(1) - bid_v)            (independent of v's own bid:
                    v wins exactly when its bid exceeds p_v)
    V(-v)         = M_v(0)                                     (welfare without v, for VCG)
and, from pairwise max-marginals of interfering neighbours,
    e_v           = interference that v bears in the best allocation in which v wins.
Consequences used by the equilibrium code:
    pay-as-bid utility of ANY deviation bid b:   1{b > p_v} * (value - e_v - b)
    VCG payment of a winner:                     p_v - e_v     (utility = value - p_v)

solve modes:  0 = welfare only (forward sweep);  1 = + critical bids and winners;
              2 = + borne interference e (needed for utilities / best responses).

Mechanism variants (TropicalWDP arguments):
  kappa_obj   interference strength in the auctioneer's objective (0 = interference-blind WDP)
  kappa_bear  interference strength the winners actually bear (e); both default to model.kappa
  reserve     (n_var,) reserve per variable, treated as a seller cost: the WDP maximises
              sum(bid - reserve) - interference; critical bids are returned in bid units
              (crit = critical adjusted bid + reserve), so a bidder still wins iff bid > crit.

Requires: torch numpy.  This PyTorch version is the correctness reference and the first
throughput baseline (add + amax passes, memory-bandwidth bound); a fused kernel can replace the
inner loop later without changing the interface.
"""
import math
from types import SimpleNamespace

import numpy as np
import torch

NEG = -1.0e30          # "minus infinity" for hard conflicts (finite: no NaN from inf - inf)


# ================================================================================ planning
def make_plan(model):
    """Sweep bookkeeping: for step t (adding variable order[t]) the tensor dims before
    elimination, the earlier neighbours, and the variables that can be maximised out."""
    order = [int(v) for v in model.order]
    pos = {v: t for t, v in enumerate(order)}
    nbrs = {v: set() for v in order}
    for (u, v) in model.pairs:
        nbrs[u].add(v)
        nbrs[v].add(u)
    last = {v: max([pos[v]] + [pos[u] for u in nbrs[v]]) for v in order}
    live, steps = [], []
    for t, i in enumerate(order):
        dims = live + [i]
        nb = [j for j in live if j in nbrs[i]]
        elim = [v for v in dims if last[v] <= t]
        live = [v for v in dims if last[v] > t]
        steps.append(dict(i=i, dims=dims, nb=nb, elim=elim, live=list(live)))
    if live:
        raise RuntimeError("plan error: variables left on the frontier")
    return steps


def plan_stats(model, steps=None):
    """Contraction width and work of the sweep (python ints, no overflow)."""
    steps = steps if steps is not None else make_plan(model)
    K = [int(k) for k in model.K]
    sizeA = [math.prod(K[v] for v in s["dims"]) for s in steps]
    sizeL = [math.prod(K[v] for v in s["live"]) for s in steps]
    return dict(n_var=len(K), n_steps=len(steps),
                max_frontier_vars=max(len(s["dims"]) for s in steps),
                maxA=max(sizeA), log2_maxA=math.log2(max(sizeA)),
                work=sum(sizeA),            # table entries touched by one sweep (entry-steps)
                store=sum(sizeL))           # entries of the stored backward messages


# ================================================================================ solver
class TropicalWDP:
    def __init__(self, model, device="cuda", dtype=torch.float32,
                 kappa_obj=None, kappa_bear=None, reserve=None):
        self.m = model
        self.dev = torch.device(device)
        self.dtype = dtype
        K = [int(k) for k in model.K]
        self.K = K
        self.n_var = len(K)
        plan = make_plan(model)
        self.stats = plan_stats(model, plan)
        self.kappa_obj = float(model.kappa if kappa_obj is None else kappa_obj)
        self.kappa_bear = float(model.kappa if kappa_bear is None else kappa_bear)
        c_obj = self.kappa_obj * model.u0           # per side and shared cell edge, in the WDP
        c_side = self.kappa_bear * model.u0         # per side and shared cell edge, borne
        if reserve is None:
            self.rvar = None
        else:
            r = np.asarray(reserve, dtype=np.float64).ravel()
            if r.shape[0] != self.n_var:
                raise ValueError("reserve must have one entry per variable")
            self.rvar = torch.as_tensor(r, device=self.dev, dtype=dtype) if np.any(r != 0.0) else None
        self.steps = []
        for s in plan:
            i, dims = s["i"], s["dims"]
            n = len(dims)
            pair = torch.zeros([1] * n + [K[i]], dtype=torch.float64)
            softs = []
            for j in s["nb"]:
                hard, nsh = model.pairs[(j, i)]     # j is earlier than i in the sweep order
                tab = np.where(hard, NEG, -2.0 * c_obj * nsh.astype(np.float64))
                aj = dims.index(j)
                shp = [1] * (n + 1)
                shp[1 + aj] = K[j]
                shp[n] = K[i]
                pair = pair + torch.from_numpy(np.ascontiguousarray(tab)).reshape(shp)
                if nsh.any() and c_side > 0.0:
                    share = torch.from_numpy(c_side * nsh.astype(np.float64))   # (K_j, K_i)
                    oth = tuple(ax for ax in range(1, n) if ax != 1 + aj)
                    softs.append(SimpleNamespace(
                        j=j, oth=oth,
                        share=share.to(self.dev, dtype).contiguous(),
                        shareT=share.t().to(self.dev, dtype).contiguous(),
                        ar_j=torch.arange(K[j], device=self.dev)))
            self.steps.append(SimpleNamespace(
                i=i, Ki=K[i], o0=int(model.var_opt0[i]),
                pair=pair.to(self.dev, dtype),
                ushape=(-1,) + (1,) * (n - 1) + (K[i],),
                elim_axes=tuple(1 + dims.index(v) for v in s["elim"]),
                gshape=tuple(1 if v in s["elim"] else K[v] for v in dims),
                red_axes=tuple(range(1, n)),
                softs=softs,
                ar=torch.arange(K[i], device=self.dev)))
        # economy-level index tensors (see solve_economy)
        self.members = torch.as_tensor(model.members, device=self.dev)
        self.loc_var = torch.as_tensor(model.loc_var, device=self.dev)
        self.ar_local = torch.arange(model.n_local, device=self.dev)

    @torch.no_grad()
    def solve(self, bid, mode=2):
        """bid: (B, n_opt) weights of the non-zero states (variable by variable).
        Returns dict(W[B]) for mode 0, else dict(W[B], p[B,n_opt], win[B,n_opt], cons, e)."""
        if bid.dtype != self.dtype or bid.device != self.dev:
            bid = bid.to(self.dev, self.dtype)
        B = bid.shape[0]
        steps = self.steps
        T = len(steps)
        z = bid.new_zeros(B, 1)
        us = [torch.cat([z, bid[:, st.o0:st.o0 + st.Ki - 1]], dim=1) for st in steps]

        if mode == 0:
            F = bid.new_zeros(B)
            for t, st in enumerate(steps):
                A = F.unsqueeze(-1) + (st.pair + us[t].view(st.ushape))
                F = A.amax(dim=st.elim_axes) if st.elim_axes else A
            return dict(W=F)

        # ---- backward sweep: G[t] = best value of everything not yet added before step t,
        #      as a function of the frontier before step t
        G = [None] * (T + 1)
        G[T] = bid.new_zeros(B)
        for t in range(T - 1, -1, -1):
            st = steps[t]
            X = G[t + 1].reshape((B,) + st.gshape) + (st.pair + us[t].view(st.ushape))
            G[t] = X.amax(dim=-1)
            del X
        Wst = G[0]

        # ---- forward sweep: max-marginals (and conditional interference) --------------------
        Ms = [None] * self.n_var
        Es = [bid.new_zeros(B, k) for k in self.K] if mode == 2 else None
        F = bid.new_zeros(B)
        for t, st in enumerate(steps):
            A = F.unsqueeze(-1) + (st.pair + us[t].view(st.ushape))
            Gn = G[t + 1].reshape((B,) + st.gshape)
            if st.elim_axes:
                F = A.amax(dim=st.elim_axes)
                S = A.add_(Gn)                       # A is no longer needed
            else:
                F = A
                S = A + Gn
            G[t + 1] = None
            Ms[st.i] = S.amax(dim=st.red_axes) if st.red_axes else S
            if mode == 2:
                for sf in st.softs:
                    Mp = S.amax(dim=sf.oth) if sf.oth else S        # (B, K_j, K_i)
                    tj = Mp.argmax(dim=1)                            # best z_j given z_i
                    ti = Mp.argmax(dim=2)                            # best z_i given z_j
                    Es[st.i] += sf.shareT[st.ar, tj]                 # (B, K_i)
                    Es[sf.j] += sf.share[sf.ar_j, ti]                # (B, K_j)
                    del Mp
            del S, A, Gn

        # ---- per-option results --------------------------------------------------------------
        ps, ws = [None] * self.n_var, [None] * self.n_var
        cons = Wst.new_zeros(())
        for t, st in enumerate(steps):
            M = Ms[st.i]
            top = M.topk(2, dim=1)
            best, second, arg = top.values[:, 0:1], top.values[:, 1:2], top.indices[:, 0:1]
            isb = st.ar[None, :] == arg                              # (B, K)
            alt = torch.where(isb, second, best)                     # best value with z_v != s
            ps[st.i] = (alt - (M - us[t]))[:, 1:]
            ws[st.i] = isb[:, 1:]
            cons = torch.maximum(cons, (best[:, 0] - Wst).abs().max())
        out = dict(W=Wst, p=torch.cat(ps, dim=1), win=torch.cat(ws, dim=1), cons=cons)
        if mode == 2:
            out["e"] = torch.cat([E[:, 1:] for E in Es], dim=1)
        return out


# ================================================================================ economy level
def group_bids(solver, bids):
    """(B, n_bidders) bids -> (B, n_var) variable weights (highest local bid per licence;
    regional bids) plus what is needed to map the results back to bidders."""
    md = solver.m
    B = bids.shape[0]
    pad = torch.cat([bids, bids.new_full((B, 1), -1.0)], dim=1)     # dummy bidder: bid -1
    mb = pad[:, solver.members]                                      # (B, n_lv, Kmax >= 2)
    top = mb.topk(2, dim=2)
    first = top.values[:, :, 0]
    second = top.values[:, :, 1].clamp_min(0.0)
    top_bidder = solver.members.unsqueeze(0).expand(B, -1, -1).gather(
        2, top.indices[:, :, 0:1]).squeeze(2)                        # (B, n_lv)
    u = torch.cat([first, bids[:, md.n_local:]], dim=1)
    return u, (first, second, top_bidder)


@torch.no_grad()
def solve_economy(solver, bids, mode=2):
    """Exact WDP for a batch of bid profiles of the strip economy.
    bids: (B, n_bidders).  Returns per BIDDER (locals first, then regionals):
        crit[B, n]  critical bid: the bidder wins iff its bid exceeds crit (independent of its bid)
        win[B, n]   winner in the optimal allocation
        e[B, n]     interference borne if it wins (mode 2)
    and W[B] (optimal welfare at the reported bids), cons (max |max_s M_v(s) - W|)."""
    md = solver.m
    if bids.dtype != solver.dtype or bids.device != solver.dev:
        bids = bids.to(solver.dev, solver.dtype)
    u, (first, second, top_bidder) = group_bids(solver, bids)
    if solver.rvar is not None:
        u = u - solver.rvar.unsqueeze(0)                             # reserve = seller cost
    out = solver.solve(u, mode)
    if mode == 0:
        return dict(W=out["W"])
    n_lv, lv = md.n_lv, solver.loc_var
    p = out["p"] if solver.rvar is None else out["p"] + solver.rvar.unsqueeze(0)   # bid units
    is_top = top_bidder[:, lv] == solver.ar_local[None, :]           # (B, m)
    rival = torch.where(is_top, second[:, lv], first[:, lv])         # best other bid, same licence
    res = dict(W=out["W"], cons=out["cons"],
               crit=torch.cat([torch.maximum(rival, p[:, lv]), p[:, n_lv:]], dim=1),
               win=torch.cat([is_top & out["win"][:, lv], out["win"][:, n_lv:]], dim=1))
    if mode == 2:
        res["e"] = torch.cat([out["e"][:, lv], out["e"][:, n_lv:]], dim=1)
    return res


def sample_values(econ, B, seed=None, device="cpu", dtype=torch.float32):
    """Values (B, n_bidders): locals U[0, 1], regionals U[0, vmax].  With a seed the draws are
    generated on the CPU in float64 (identical on every machine and for every granularity)."""
    vmax = torch.as_tensor(econ["vmax"], dtype=torch.float64)
    if seed is None:
        return torch.rand(B, len(vmax), device=device, dtype=dtype) * vmax.to(device, dtype)
    gen = torch.Generator().manual_seed(int(seed))
    v = torch.rand(B, len(vmax), generator=gen, dtype=torch.float64) * vmax
    return v.to(device, dtype)


# ================================================================================ brute force
class BruteEconomy:
    """Independent check: enumerates all subsets of bidders of a tiny economy directly from the
    geometry (dense cell masks; shares no code with ge_model / the sweep)."""

    def __init__(self, econ, g, local_local=True):
        W, N, ell = econ["W"], econ["N"], econ["ell"]
        m, R = econ["n_local"], econ["n_regional"]
        nb = m + R
        if nb > 20:
            raise ValueError(f"brute force needs <= 20 bidders, got {nb}")
        mask = np.zeros((nb, W, N), bool)
        for k in range(m):
            r0 = (int(econ["loc_row"][k]) // g) * g
            c0 = (int(econ["loc_col"][k]) // g) * g
            mask[k, r0:r0 + g, c0:c0 + g] = True
        for k in range(R):
            a = int(econ["reg_start"][k])
            mask[m + k, :, a:a + ell] = True
        total = 1 << nb
        idx = np.arange(total, dtype=np.int64)
        x = ((idx[None, :] >> np.arange(nb, dtype=np.int64)[:, None]) & 1).astype(bool)
        bad = np.zeros(total, bool)
        edges = np.zeros(total)
        nsh = np.zeros((nb, nb), np.int64)
        for i in range(nb):
            for j in range(i + 1, nb):
                both = x[i] & x[j]
                if (mask[i] & mask[j]).any():
                    bad |= both
                    continue
                if not local_local and i < m and j < m:
                    continue
                a, b = mask[i], mask[j]
                n = int((a[:-1] & b[1:]).sum() + (a[1:] & b[:-1]).sum()
                        + (a[:, :-1] & b[:, 1:]).sum() + (a[:, 1:] & b[:, :-1]).sum())
                nsh[i, j] = nsh[j, i] = n
                if n:
                    edges[both] += n
        self.nb, self.x, self.bad, self.edges, self.nsh = nb, x, bad, edges, nsh

    def eval(self, bids, kappa, u0, kappa_bear=None, reserve=None):
        """bids: (n_bidders,) float64 -> W, crit[n], e[n], win[n].
        kappa: interference in the objective; kappa_bear: interference borne (default kappa);
        reserve: (n_bidders,) seller-cost reserve (objective uses bid - reserve; crit in bid units)."""
        bids = np.asarray(bids, np.float64)
        r = np.zeros(self.nb) if reserve is None else np.asarray(reserve, np.float64)
        adj = bids - r
        x, nb, c = self.x, self.nb, kappa * u0
        cb = c if kappa_bear is None else kappa_bear * u0
        gross = np.zeros(x.shape[1])
        for k in range(nb):
            gross[x[k]] += adj[k]
        obj = np.where(self.bad, -np.inf, gross - 2.0 * c * self.edges)
        best = int(obj.argmax())
        crit, e = np.empty(nb), np.empty(nb)
        for k in range(nb):
            o1 = np.where(x[k], obj, -np.inf)
            c1 = int(o1.argmax())
            m0 = np.where(x[k], -np.inf, obj).max()
            crit[k] = m0 - (o1[c1] - adj[k]) + r[k]
            e[k] = cb * float((self.nsh[k] * x[:, c1]).sum())
        return float(obj[best]), crit, e, x[:, best].copy()
