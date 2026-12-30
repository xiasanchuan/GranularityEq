#!/usr/bin/env python3
"""
Bayes-Nash equilibrium of the pay-as-bid (first-price) package auction on the strip economy,
by iterated best responses computed from critical bids.

Mechanism: bidders report bids; the auctioneer solves the interference-aware WDP on the reports
(max sum of bids - 2*kappa*u0*edges) and every winner pays its bid.  Utility of a winner with
value v, bid b, borne interference e:  v - e - b.

Key structure (see ge_tropical.py): for fixed bids of the others, bidder i wins iff its bid
exceeds a critical bid crit_i, and crit_i and the interference e_i it would bear do not depend
on i's own bid or value.  One exact solve of a sampled profile therefore gives ONE draw of
(crit_i, e_i) for EVERY bidder, and the expected utility of ANY bid b at value v is
        u_i(v, b) = (v - b) * H_i(b) - J_i(b),
        H_i(b) = P(crit_i < b),   J_i(b) = E[e_i ; crit_i < b]
so best responses, ex-ante utilities and the utility loss (epsilon of the eps-BNE) need no
further optimisation.  H_i, J_i are histograms on a bid grid (per bidder).

Strategies: one per bidder (so they may depend on the position), piecewise linear in the value
on a grid of nv points.  Update: beta <- (1 - eta) * beta + eta * BR(beta), eta decreasing.
Indifferent types (no chance to win) bid the highest undominated bid (close to their value).

Commands
  python ge_equilibrium.py check  --device cuda:0
        4 symmetric locals, one licence = first-price auction; must return bid = 0.75 * value.
  python ge_equilibrium.py run    --preset W8 --g 1 --kappa 0.5 --device cuda:0
  python ge_equilibrium.py sweep  --preset W8 --kappas 0,0.25,0.5,1 --devices cuda:0,cuda:1,cuda:2,cuda:3
        one job per (g, kappa, seed), one job per GPU at a time; finished jobs are skipped;
        PU1 and PU3 can run the same command in the same directory (jobs are claimed by files).
  python ge_equilibrium.py table  --preset W8
  python ge_equilibrium.py check2 --device cpu
        brute-force check of the mechanism variants below on a tiny economy.

Mechanism / economy variants (all default to the original model; they are part of the job tag):
  --lam L            local scalability: a local's value for its g x g licence is
                     v * (1 + L * (g^2 - 1)), v ~ U[0, 1] (L = 0: only the home cell is useful)
  --wdp blind        the auctioneer ignores interference in the WDP (bidders still bear it)
  --local_local 0    no interference between two local winners (changes the economy)
  --reserve_kappa R  each local pays at least r = 2 * R * u0 * (boundary cell edges of its licence),
                     r treated as a seller cost in the WDP (r = R at g = 1 for an interior cell)
  Non-default --alpha, --rho, --init (initial strategy bid = init * value) and --seed_learn are
  also part of the job tag (suffixes _a, _rho, _init, _sl), so replicates never overwrite each other.
  The first best (and VCG) always use the interference-aware WDP of the same economy.
  welfare_mech_truth = welfare of the mechanism's allocation at truthful bids, so
  W_fb - W_eq = (W_fb - W_mech_truth) [allocative] + (W_mech_truth - W_eq) [strategic].
  eps_*_abs = utility loss against a best response, in units of the mean value of that class.

Outputs (eq_out/<preset>/): <job>.json (metrics, history), <job>.npz (strategies, per-bidder
utilities / win probabilities / positions), logs/<job>.log.
"""
import argparse
import collections
import glob
import itertools
import json
import math
import os
import queue
import re
import socket
import subprocess
import sys
import threading
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ge_bench import PRESETS, auto_batch, dtype_of, is_oom, mem_budget, sync  # noqa: E402


def get_preset(name):
    """Presets of ge_bench, plus CHAIN<n>: a 1 x n strip of n locals and ONE global bidder that
    wants all n cells (the L...LG chain used for the n-scaling test of the threshold problem)."""
    if name in PRESETS:
        return PRESETS[name]
    m = re.fullmatch(r"CHAIN(\d+)", name)
    if m:
        n = int(m.group(1))
        if n < 1:
            raise ValueError("CHAIN<n> needs n >= 1")
        return dict(W=1, N=n, ell=n, stride=n, gs=(1,))
    raise KeyError(f"unknown preset {name}")
from ge_model import build_model, make_economy  # noqa: E402
from ge_tropical import BruteEconomy, TropicalWDP, sample_values, solve_economy  # noqa: E402

F64 = torch.float64
EVAL_CHUNK = 4096          # evaluation draws are generated in seeded chunks of this size
LEARN_ARGS = [("iters", int, 40, "max. best-response iterations"),
              ("min_iters", int, 10, "no early stop before this iteration"),
              ("samples", int, 1 << 17, "sampled profiles per iteration"),
              ("n_eval", int, 1 << 17, "profiles of the final evaluation"),
              ("nv", int, 65, "value grid points of a strategy"),
              ("nbins", int, 400, "bid grid cells per bidder"),
              ("eta0", float, 0.5, "initial step"),
              ("eta_min", float, 0.1, "final step"),
              ("eta_tau", float, 8.0, "step decay: eta = max(eta_min, eta0 / (1 + it / tau))"),
              ("gamma", float, 0.5, "weight of the previous iterations' histograms"),
              ("eps_tol", float, 0.003, "early stop: relative utility loss below this, 3 times"),
              ("init", float, 1.0, "initial strategy: bid = init * value"),
              ("rho", float, 1.0, "share of cells with a local bidder"),
              ("alpha", float, 1.0, "regional value scale"),
              ("mem_frac", float, 0.5, "share of free GPU memory to use"),
              ("bmax", int, 1 << 16, "largest batch"),
              ("dtype", str, "float32", "solver precision"),
              ("seed_learn", int, 0, "seed of the learning draws"),
              ("avg_last", int, 0, "evaluate the average strategy of the last N iterations (0: last iterate)"),
              ("lam", float, 0.0, "local scalability: licence value = v * (1 + lam * (g^2 - 1))"),
              ("wdp", str, "aware", "aware: WDP subtracts interference; blind: WDP ignores it"),
              ("local_local", int, 1, "1: interference between two local winners; 0: off"),
              ("reserve_kappa", float, 0.0, "local reserve = 2 * reserve_kappa * u0 * boundary edges")]


# ================================================================================ strategies
class Strategies:
    def __init__(self, vmax, nv, nbins, dev, init):
        self.nv, self.nbins = int(nv), int(nbins)
        self.vmax = torch.as_tensor(np.asarray(vmax), dtype=F64, device=dev)          # (nb,)
        self.vgrid = self.vmax[:, None] * torch.linspace(0.0, 1.0, self.nv, dtype=F64, device=dev)[None, :]
        self.bgrid = self.vmax[:, None] * torch.linspace(0.0, 1.0, self.nbins + 1, dtype=F64, device=dev)[None, :]
        self.inv_dv = (self.nv - 1) / self.vmax
        self.inv_db = self.nbins / self.vmax
        self.beta = float(init) * self.vgrid.clone()                                   # (nb, nv)
        w = torch.ones(self.nv, dtype=F64, device=dev)
        w[0] = w[-1] = 0.5
        self.wv = w / (self.nv - 1)                                                    # E over v

    def bids(self, vals):
        """vals (B, nb) -> bids (B, nb): linear interpolation of beta on the value grid."""
        dt = vals.dtype
        x = (vals * self.inv_dv.to(dt)).clamp_(0.0, self.nv - 1.0)
        i0 = x.floor().clamp_(max=self.nv - 2.0)
        f = x - i0
        i0 = i0.long().unsqueeze(-1)
        bexp = self.beta.to(dt).unsqueeze(0).expand(vals.shape[0], -1, -1)
        b0 = bexp.gather(2, i0).squeeze(-1)
        b1 = bexp.gather(2, i0 + 1).squeeze(-1)
        return b0 + f * (b1 - b0)


class Hist:
    """Per-bidder histograms of the critical bid (and of the interference borne) on the bid grid.
    Cell k = [b_k, b_{k+1}); cell nbins = critical bid above the largest grid bid."""

    def __init__(self, nb, nbins, dev):
        self.nb, self.nbins = nb, nbins
        self.size = nb * (nbins + 1)
        self.offs = torch.arange(nb, device=dev) * (nbins + 1)
        self.counts = torch.zeros(self.size, dtype=F64, device=dev)
        self.esum = torch.zeros(self.size, dtype=F64, device=dev)
        self.M = 0.0

    def decay(self, gamma):
        self.counts *= gamma
        self.esum *= gamma
        self.M *= gamma

    def add(self, crit, e, inv_db):
        k = (crit.double() * inv_db).floor().clamp_(0, self.nbins).long()             # (B, nb)
        idx = (k + self.offs).flatten()
        self.counts += torch.bincount(idx, minlength=self.size).double()
        self.esum += torch.bincount(idx, weights=e.double().flatten(), minlength=self.size)
        self.M += crit.shape[0]

    def cdf(self):
        """H[i, k] = P(crit_i < b_k), J[i, k] = E[e_i ; crit_i < b_k], k = 0..nbins."""
        c = self.counts.view(self.nb, self.nbins + 1)[:, :self.nbins].cumsum(1) / self.M
        j = self.esum.view(self.nb, self.nbins + 1)[:, :self.nbins].cumsum(1) / self.M
        z = c.new_zeros(self.nb, 1)
        return torch.cat([z, c], 1), torch.cat([z, j], 1)


def best_response(Hc, Jc, vgrid, bgrid, chunk=256):
    """Grid best response for every bidder and value grid point; bids above the value are
    excluded; exact ties (types that cannot win) are resolved towards the highest bid."""
    brs, ubs = [], []
    for lo in range(0, Hc.shape[0], chunk):
        H, J = Hc[lo:lo + chunk, None, :], Jc[lo:lo + chunk, None, :]
        v, b = vgrid[lo:lo + chunk, :, None], bgrid[lo:lo + chunk, None, :]
        U = (v - b) * H - J
        U = U.masked_fill(b > v * (1.0 + 1e-12) + 1e-12, float("-inf"))
        scale = v.amax(dim=1, keepdim=True).clamp_min(1e-300)
        k = (U + 1e-12 * b / scale).argmax(dim=2)                                      # (n, nv)
        ubs.append(U.gather(2, k.unsqueeze(-1)).squeeze(-1))
        brs.append(bgrid[lo:lo + chunk].gather(1, k))
    br = torch.cat(brs).cummax(dim=1).values                                           # monotone
    return br, torch.cat(ubs)


def interp_rows(Fc, x, nbins):
    k0 = x.floor().clamp(max=nbins - 1.0)
    f = x - k0
    k0 = k0.long()
    a = Fc.gather(1, k0)
    return a + f * (Fc.gather(1, k0 + 1) - a)


def analyse(st, hist):
    """Best response, and ex-ante utilities of the best response and of the current strategy
    (both from the histograms; E over the bidder's own value by the trapezoid rule)."""
    Hc, Jc = hist.cdf()
    br, ubr = best_response(Hc, Jc, st.vgrid, st.bgrid)
    x = (st.beta * st.inv_db[:, None]).clamp(0.0, float(st.nbins))
    ucur = (st.vgrid - st.beta) * interp_rows(Hc, x, st.nbins) - interp_rows(Jc, x, st.nbins)
    return br, (ubr * st.wv).sum(1), (ucur * st.wv).sum(1)


def rel_loss(U_br, U_cur):
    if U_br.numel() == 0:
        return 0.0
    return float(((U_br - U_cur).sum() / U_br.sum().clamp_min(1e-300)).item())


# ================================================================================ one equilibrium
def local_scale(g, lam):
    return 1.0 + float(lam) * (int(g) * int(g) - 1)


def mechanism_solvers(md, kappa, a, dev, dt):
    """(first-best solver, mechanism solver); the same object when the mechanism is the default."""
    if a.wdp not in ("aware", "blind"):
        raise ValueError(f"--wdp must be aware or blind, got {a.wdp}")
    sv_fb = TropicalWDP(md, dev, dt)
    reserve = None
    if a.reserve_kappa != 0.0:
        reserve = np.zeros(md.n_var)
        reserve[:md.n_lv] = 2.0 * a.reserve_kappa * md.u0 * md.boundary[:md.n_lv]
    if a.wdp == "aware" and reserve is None:
        return sv_fb, sv_fb
    sv = TropicalWDP(md, dev, dt, kappa_obj=(0.0 if a.wdp == "blind" else kappa),
                     kappa_bear=kappa, reserve=reserve)
    return sv_fb, sv


def run_equilibrium(econ, g, kappa, a, dev, log=print):
    dt = dtype_of(a.dtype)
    itemsize = 8 if a.dtype == "float64" else 4
    md = build_model(econ, g, kappa, local_local=bool(a.local_local))
    sv_fb, sv = mechanism_solvers(md, kappa, a, dev, dt)
    s_g = local_scale(g, a.lam)
    if s_g != 1.0:                                   # same uniform draws, scaled local values
        econ = dict(econ)
        vmax = np.array(econ["vmax"], dtype=np.float64)
        vmax[:econ["n_local"]] *= s_g
        econ["vmax"] = vmax
    if dev.type == "cuda":
        torch.cuda.empty_cache()
    B = max(1, min(a.samples, auto_batch(sv.stats, 2, itemsize, mem_budget(dev, a.mem_frac), a.bmax)))
    m, nb = econ["n_local"], econ["n_bidders"]
    cells = econ["W"] * econ["N"]
    reg_area = float(econ["W"] * econ["ell"])
    st = Strategies(econ["vmax"], a.nv, a.nbins, dev, a.init)
    hist = Hist(nb, a.nbins, dev)
    torch.manual_seed(a.seed_learn)
    log(f"economy: W={econ['W']} N={econ['N']} g={g} kappa={kappa} locals={m} regionals={nb - m} "
        f"log2(maxA)={sv.stats['log2_maxA']:.1f} batch={B} device={dev}")
    log(f"variant: lam={a.lam:g} (local value scale {s_g:g}) wdp={a.wdp} local_local={int(a.local_local)} "
        f"reserve_kappa={a.reserve_kappa:g}")
    log(f"{'it':>3} {'eta':>5} {'d_beta':>8} {'loss_loc':>9} {'loss_reg':>9} {'welf/cell':>9} "
        f"{'rev/cell':>9} {'reg.win':>8} {'s':>7}")
    history, n_solves, good = [], 0, 0
    avg_buf = collections.deque(maxlen=int(a.avg_last)) if int(a.avg_last) > 0 else None
    t_start = time.perf_counter()

    # ---------------------------------------------------------------- learning
    for it in range(a.iters):
        t0 = time.perf_counter()
        hist.decay(a.gamma)
        Wsum = torch.zeros((), dtype=F64, device=dev)
        rev = torch.zeros((), dtype=F64, device=dev)
        nreg = torch.zeros((), dtype=F64, device=dev)
        done = 0
        while done < a.samples:
            n = min(B, a.samples - done)
            try:
                v = sample_values(econ, n, None, dev, dt)
                b = st.bids(v)
                o = solve_economy(sv, b, 2)
            except RuntimeError as ex:
                if not is_oom(ex) or B == 1:
                    raise
                B = max(1, B // 2)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            hist.add(o["crit"], o["e"], st.inv_db)
            w = o["win"]
            Wsum += (w * (v - o["e"])).double().sum()
            rev += (w * b).double().sum()
            nreg += w[:, m:].double().sum()
            done += n
        n_solves += done
        br, U_br, U_cur = analyse(st, hist)
        loss_l, loss_r = rel_loss(U_br[:m], U_cur[:m]), rel_loss(U_br[m:], U_cur[m:])
        eta = max(a.eta_min, a.eta0 / (1.0 + it / a.eta_tau))
        d_beta = float(((br - st.beta).abs() / st.vmax[:, None]).mean().item())
        st.beta = (1.0 - eta) * st.beta + eta * br
        if avg_buf is not None:
            avg_buf.append(st.beta.clone())
        sync(dev)
        row = dict(it=it, eta=eta, d_beta=d_beta, loss_local=loss_l, loss_regional=loss_r,
                   welfare_per_cell=float(Wsum.item()) / (done * cells),
                   revenue_per_cell=float(rev.item()) / (done * cells),
                   regional_winners=float(nreg.item()) / done, seconds=time.perf_counter() - t0)
        history.append(row)
        log(f"{it:>3} {eta:>5.2f} {d_beta:>8.5f} {loss_l:>9.5f} {loss_r:>9.5f} "
            f"{row['welfare_per_cell']:>9.5f} {row['revenue_per_cell']:>9.5f} "
            f"{row['regional_winners']:>8.3f} {row['seconds']:>7.1f}")
        good = good + 1 if (max(loss_l, loss_r) < a.eps_tol and it + 1 >= a.min_iters
                            and avg_buf is None) else 0          # no early stop when averaging
        if good >= 3:
            break
    t_learn = time.perf_counter() - t_start
    if avg_buf is not None and len(avg_buf) > 0:
        st.beta = torch.stack(list(avg_buf)).mean(0)      # averaged iterate (monotone in v)
        log(f"evaluating the average of the last {len(avg_buf)} iterates")

    # ---------------------------------------------------------------- evaluation (fresh draws)
    t0 = time.perf_counter()
    hist_e = Hist(nb, a.nbins, dev)
    z = lambda: torch.zeros(nb, dtype=F64, device=dev)  # noqa: E731
    pw, paid, gross, borne, bsum = z(), z(), z(), z(), z()
    pw_fb, borne_fb, pay_vcg = z(), z(), z()
    W_fb = torch.zeros((), dtype=F64, device=dev)
    W_mt = torch.zeros((), dtype=F64, device=dev)    # mechanism allocation at truthful bids
    pw_mt = z()
    cons = 0.0
    n_chunks = max(1, math.ceil(a.n_eval / EVAL_CHUNK))
    S = 0
    for c in range(n_chunks):
        V = sample_values(econ, EVAL_CHUNK, seed=1_000_000 + 1000 * econ["seed"] + c, dtype=F64)
        lo = 0
        while lo < EVAL_CHUNK:
            v = V[lo:lo + B].to(dev, dt)
            try:
                b = st.bids(v)
                o = solve_economy(sv, b, 2)          # equilibrium bids
                t = solve_economy(sv_fb, v, 2)       # truthful bids, aware WDP: first best and VCG
                tm = t if sv is sv_fb else solve_economy(sv, v, 2)   # mechanism at truthful bids
            except RuntimeError as ex:
                if not is_oom(ex) or B == 1:
                    raise
                B = max(1, B // 2)
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                continue
            hist_e.add(o["crit"], o["e"], st.inv_db)
            w, v64, b64, e64 = o["win"].double(), v.double(), b.double(), o["e"].double()
            pw += w.sum(0)
            paid += (w * b64).sum(0)
            gross += (w * v64).sum(0)
            borne += (w * e64).sum(0)
            bsum += b64.sum(0)
            wt = t["win"].double()
            pw_fb += wt.sum(0)
            borne_fb += (wt * t["e"].double()).sum(0)
            pay_vcg += (wt * (t["crit"] - t["e"]).double()).sum(0)
            W_fb += t["W"].double().sum()
            wm = tm["win"].double()
            pw_mt += wm.sum(0)
            W_mt += (wm * (v64 - tm["e"].double())).sum()
            cons = max(cons, float(o["cons"].item()), float(t["cons"].item()), float(tm["cons"].item()))
            lo += v.shape[0]
            S += v.shape[0]
    n_solves += (2 if sv is sv_fb else 3) * S
    br, U_br, U_cur_grid = analyse(st, hist_e)
    U_mc = (gross - borne - paid) / S                 # realised ex-ante utility (no grid)
    sync(dev)
    t_eval = time.perf_counter() - t0

    Wfb = float(W_fb.item())
    Weq = float((gross - borne).sum().item())
    Wmt = float(W_mt.item())

    def cls(x, sl):
        return float(x[sl].sum().item())

    L, R = slice(0, m), slice(m, nb)
    worst_scale_l = float(U_br[L].mean().clamp_min(1e-300).item())
    ev = st.vmax / 2.0                                  # mean value of every bidder

    def eps_abs(U_cur, sl):                             # loss in units of the class' mean value
        if sl.stop - sl.start <= 0:
            return 0.0
        return float(((U_br[sl] - U_cur[sl]).mean() / ev[sl].mean()).item())

    res = dict(
        W=econ["W"], N=econ["N"], g=int(g), kappa=float(kappa), seed=econ["seed"],
        n_local=m, n_regional=nb - m, ell=econ["ell"], stride=econ["stride"],
        rho=econ["rho"], alpha=econ["alpha"], u0=md.u0, mechanism="pay-as-bid",
        lam=float(a.lam), local_value_scale=s_g, wdp=a.wdp, local_local=int(a.local_local),
        reserve_kappa=float(a.reserve_kappa), variant=variant_tag(a.lam, a),
        efficiency=Weq / Wfb,
        efficiency_mech_truth=Wmt / Wfb,
        welfare_mech_truth_per_cell=Wmt / (S * cells),
        local_winners_mech_truth=cls(pw_mt, L) / S,
        welfare_eq_per_cell=Weq / (S * cells), welfare_fb_per_cell=Wfb / (S * cells),
        revenue_eq_over_fb=cls(paid, slice(0, nb)) / Wfb,
        revenue_vcg_over_fb=cls(pay_vcg, slice(0, nb)) / Wfb,
        surplus_local_over_fb=cls(gross - borne - paid, L) / Wfb,
        surplus_regional_over_fb=cls(gross - borne - paid, R) / Wfb,
        interference_over_gross_eq=cls(borne, slice(0, nb)) / max(cls(gross, slice(0, nb)), 1e-300),
        interference_over_fb_welfare_fb=cls(borne_fb, slice(0, nb)) / Wfb,
        local_winners_eq=cls(pw, L) / S, local_winners_fb=cls(pw_fb, L) / S,
        regional_winners_eq=cls(pw, R) / S, regional_winners_fb=cls(pw_fb, R) / S,
        regional_area_eq=cls(pw, R) * reg_area / (S * cells),
        regional_area_fb=cls(pw_fb, R) * reg_area / (S * cells),
        area_sold_eq=(cls(pw, L) * g * g + cls(pw, R) * reg_area) / (S * cells),
        area_sold_fb=(cls(pw_fb, L) * g * g + cls(pw_fb, R) * reg_area) / (S * cells),
        paid_over_value_local=cls(paid, L) / max(cls(gross, L), 1e-300),
        paid_over_value_regional=cls(paid, R) / max(cls(gross, R), 1e-300),
        bid_over_value_local=float((2.0 * bsum[L] / S / st.vmax[L]).mean().item()),
        bid_over_value_regional=float((2.0 * bsum[R] / S / st.vmax[R]).mean().item()) if nb > m else 0.0,
        loss_local=rel_loss(U_br[L], U_cur_grid[L]), loss_regional=rel_loss(U_br[R], U_cur_grid[R]),
        loss_local_mc=rel_loss(U_br[L], U_mc[L]), loss_regional_mc=rel_loss(U_br[R], U_mc[R]),
        loss_worst_local=float(((U_br - U_cur_grid)[L].max() / worst_scale_l).item()),
        eps_local_abs=eps_abs(U_cur_grid, L), eps_regional_abs=eps_abs(U_cur_grid, R),
        eps_local_abs_mc=eps_abs(U_mc, L), eps_regional_abs_mc=eps_abs(U_mc, R),
        eps_worst_local_abs=float(((U_br - U_cur_grid)[L] / ev[L]).max().item()),
        iters=len(history), n_solves=int(n_solves), n_eval=int(S), batch=int(B),
        seconds_learn=t_learn, seconds_eval=t_eval, cons=cons,
        host=socket.gethostname(), device=str(dev), dtype=a.dtype,
        learn={k: getattr(a, k) for k, _, _, _ in LEARN_ARGS}, stats=sv.stats, history=history)
    arrays = dict(beta=st.beta.cpu().numpy(), vmax=st.vmax.cpu().numpy(),
                  U_br=U_br.cpu().numpy(), U_cur_grid=U_cur_grid.cpu().numpy(), U_mc=U_mc.cpu().numpy(),
                  win_eq=(pw / S).cpu().numpy(), win_fb=(pw_fb / S).cpu().numpy(),
                  mean_bid=(bsum / S).cpu().numpy(), paid=(paid / S).cpu().numpy(),
                  gross=(gross / S).cpu().numpy(), borne=(borne / S).cpu().numpy(),
                  pay_vcg=(pay_vcg / S).cpu().numpy(), win_mech_truth=(pw_mt / S).cpu().numpy(),
                  loc_row=econ["loc_row"], loc_col=econ["loc_col"], reg_start=econ["reg_start"],
                  loc_var=md.loc_var)
    log(f"\nefficiency={res['efficiency']:.5f}  welfare/cell eq={res['welfare_eq_per_cell']:.5f} "
        f"fb={res['welfare_fb_per_cell']:.5f}  revenue/W_fb eq={res['revenue_eq_over_fb']:.4f} "
        f"vcg={res['revenue_vcg_over_fb']:.4f}")
    log(f"regional area eq={res['regional_area_eq']:.3f} fb={res['regional_area_fb']:.3f}  "
        f"utility loss local={res['loss_local']:.5f} regional={res['loss_regional']:.5f} "
        f"(MC: {res['loss_local_mc']:.5f}, {res['loss_regional_mc']:.5f})  "
        f"learn {t_learn:.0f} s, eval {t_eval:.0f} s, {n_solves:.3e} solves")
    log(f"mechanism at truthful bids: efficiency={res['efficiency_mech_truth']:.5f}  "
        f"abs. eps local={res['eps_local_abs']:.2e} regional={res['eps_regional_abs']:.2e} "
        f"(worst local {res['eps_worst_local_abs']:.2e})")
    return res, arrays


def variant_tag(lam, a):
    s = ""
    if float(lam) != 0.0:
        s += f"_lam{float(lam):g}"
    if a.wdp != "aware":
        s += f"_{a.wdp}"
    if not int(a.local_local):
        s += "_noLL"
    if float(a.reserve_kappa) != 0.0:
        s += f"_res{float(a.reserve_kappa):g}"
    if float(a.alpha) != 1.0:
        s += f"_a{float(a.alpha):g}"
    if float(a.rho) != 1.0:
        s += f"_rho{float(a.rho):g}"
    if float(a.init) != 1.0:
        s += f"_init{float(a.init):g}"
    if int(getattr(a, "avg_last", 0)) > 0:
        s += f"_avg{int(a.avg_last)}"
    if int(a.seed_learn) != 0:
        s += f"_sl{int(a.seed_learn)}"
    return s


def job_tag(g, kappa, seed, a=None, lam=None):
    tag = f"g{int(g)}_k{float(kappa):g}_s{int(seed)}"
    if a is not None:
        tag += variant_tag(a.lam if lam is None else lam, a)
    return tag


def econ_from(a, seed):
    p = get_preset(a.preset)
    return make_economy(p["W"], p["N"], rho=a.rho, ell=p["ell"], stride=p["stride"],
                        alpha=a.alpha, seed=seed)


# ================================================================================ commands
def cmd_run(a):
    dev = torch.device(a.device)
    outdir = a.outdir or os.path.join("eq_out", a.preset)
    os.makedirs(outdir, exist_ok=True)
    econ = econ_from(a, a.seed)
    res, arrays = run_equilibrium(econ, a.g, a.kappa, a, dev, log=lambda s: print(s, flush=True))
    res["preset"] = a.preset
    tag = job_tag(a.g, a.kappa, a.seed, a)
    np.savez(os.path.join(outdir, tag + ".npz"), **arrays)
    tmp = os.path.join(outdir, tag + ".json.tmp")
    with open(tmp, "w") as f:
        json.dump(res, f, indent=1)
    os.replace(tmp, os.path.join(outdir, tag + ".json"))        # the .json marks the job as done
    print(f"wrote {os.path.join(outdir, tag)}.json / .npz", flush=True)


def cmd_check(a):
    """4 symmetric locals competing for one licence = first-price auction with n = 4:
    equilibrium bid 0.75 * v, efficiency 1, revenue / first-best welfare = 0.75,
    ex-ante utility 1/20 per bidder."""
    dev = torch.device(a.device)
    econ = make_economy(2, 2, rho=1.0, ell=0, stride=1, alpha=1.0, seed=0)
    a.samples, a.n_eval, a.iters, a.min_iters = 1 << 18, 1 << 17, 12, 6
    res, arr = run_equilibrium(econ, 2, 0.0, a, dev, log=lambda s: print(s, flush=True))
    vg = np.linspace(0.0, 1.0, a.nv)
    sel = vg >= 0.2
    dev_max = float(np.abs(arr["beta"][:, sel] - 0.75 * vg[sel][None, :]).max())
    ok = dev_max < 0.02 and abs(res["efficiency"] - 1.0) < 0.005 and abs(res["revenue_eq_over_fb"] - 0.75) < 0.01
    print(f"\nmax |beta(v) - 0.75 v| for v >= 0.2 : {dev_max:.4f}   (bid grid step {1.0 / a.nbins:.4f})")
    print(f"efficiency {res['efficiency']:.4f} (expected 1)   revenue/W_fb {res['revenue_eq_over_fb']:.4f} "
          f"(expected 0.75)   utility per bidder {arr['U_mc'].mean():.4f} (expected 0.0500)")
    print("CHECK PASSED" if ok else "CHECK FAILED")
    sys.exit(0 if ok else 1)


def cmd_check2(a):
    """Mechanism variants (blind WDP, no local-local interference, reserve) against brute-force
    enumeration (BruteEconomy, shares no code with the sweep) on a 2 x 8 strip with 16 locals and
    3 regionals, float64: optimal objective, critical bids, borne interference and winners."""
    dev = torch.device(a.device)
    econ = make_economy(2, 8, rho=1.0, ell=4, stride=2, alpha=1.0, seed=0)
    m, nb = econ["n_local"], econ["n_bidders"]
    rng = np.random.default_rng(12345)
    variants = [("aware", 1, 0.0), ("blind", 1, 0.0), ("aware", 0, 0.0),
                ("aware", 1, 0.3), ("blind", 0, 0.3)]
    brutes = {}
    worst, n_cases, n_badwin = 0.0, 0, 0
    print(f"economy 2 x 8: {m} locals, {nb - m} regionals")
    for g in (1, 2):
        for kappa in (0.5, 1.0):
            for wdp, ll, rk in variants:
                a2 = argparse.Namespace(**vars(a))
                a2.wdp, a2.local_local, a2.reserve_kappa = wdp, ll, rk
                md = build_model(econ, g, kappa, local_local=bool(ll))
                _, sv = mechanism_solvers(md, kappa, a2, dev, F64)
                if (g, ll) not in brutes:
                    brutes[(g, ll)] = BruteEconomy(econ, g, local_local=bool(ll))
                br = brutes[(g, ll)]
                r_b = np.zeros(nb)
                if rk:
                    r_b[:m] = 2.0 * rk * md.u0 * md.boundary[md.loc_var]
                dmax = 0.0
                for _ in range(4):
                    bids = rng.random(nb) * np.asarray(econ["vmax"])
                    o = solve_economy(sv, torch.as_tensor(bids[None, :], dtype=F64), 2)
                    Wb, cb, eb, wb = br.eval(bids, 0.0 if wdp == "blind" else kappa, md.u0,
                                             kappa_bear=kappa, reserve=r_b)
                    d = max(abs(float(o["W"][0].item()) - Wb),
                            float(np.abs(o["crit"][0].cpu().numpy() - cb).max()),
                            float(np.abs(o["e"][0].cpu().numpy() - eb).max()))
                    n_badwin += int((o["win"][0].cpu().numpy() != wb).sum())
                    dmax = max(dmax, d)
                    n_cases += 1
                worst = max(worst, dmax)
                print(f"g={g} kappa={kappa:<4} wdp={wdp:<5} local_local={ll} reserve_kappa={rk:<4} "
                      f"max |diff| = {dmax:.2e}")
    ok = worst < 1e-9 and n_badwin == 0
    print(f"\n{n_cases} profiles: max |diff| {worst:.2e}, winner mismatches {n_badwin}")
    print("CHECK2 PASSED" if ok else "CHECK2 FAILED")
    sys.exit(0 if ok else 1)


def cmd_sweep(a):
    p = get_preset(a.preset)
    gs = [int(s) for s in a.gs.split(",")] if a.gs else list(p["gs"])
    kappas = [float(s) for s in a.kappas.split(",")]
    seeds = [int(s) for s in a.seeds.split(",")]
    lams = [float(s) for s in a.lams.split(",")] if a.lams else [a.lam]
    devices = [s.strip() for s in a.devices.split(",") if s.strip()]
    outdir = a.outdir or os.path.join("eq_out", a.preset)
    os.makedirs(os.path.join(outdir, "logs"), exist_ok=True)
    jobs = sorted(itertools.product(gs, kappas, seeds, lams))    # finest (heaviest) first
    q = queue.Queue()
    for j in jobs:
        q.put(j)
    host = socket.gethostname()
    lock = threading.Lock()
    print(f"{len(jobs)} jobs on {devices} -> {outdir}", flush=True)

    def worker(dev):
        while True:
            try:
                g, kappa, seed, lam = q.get_nowait()
            except queue.Empty:
                return
            tag = job_tag(g, kappa, seed, a, lam)
            done = os.path.join(outdir, tag + ".json")
            claim = os.path.join(outdir, tag + ".claim")
            if os.path.exists(done):
                continue
            try:
                fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{host} {dev} {time.ctime()}\n".encode())
                os.close(fd)
            except FileExistsError:
                if not a.reclaim:
                    with lock:
                        print(f"[skip] {tag}: claimed by another process (use --reclaim if it is stale)", flush=True)
                    continue
            cmd = [sys.executable, os.path.abspath(__file__), "run", "--preset", a.preset,
                   "--g", str(g), "--kappa", repr(kappa), "--seed", str(seed),
                   "--device", dev, "--outdir", outdir]
            for name, _, _, _ in LEARN_ARGS:
                val = lam if name == "lam" else getattr(a, name)
                cmd += [f"--{name}", repr(val) if isinstance(val, float) else str(val)]
            t0 = time.perf_counter()
            with open(os.path.join(outdir, "logs", tag + ".log"), "w") as lf:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
            try:
                os.remove(claim)
            except OSError:
                pass
            with lock:
                print(f"[{'done' if rc == 0 else 'FAILED rc=%d' % rc}] {tag} on {host}:{dev} "
                      f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    threads = [threading.Thread(target=worker, args=(d,)) for d in devices]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    cmd_table(a)


def cmd_table(a):
    outdir = a.outdir or os.path.join("eq_out", a.preset)
    rows = []
    for fn in glob.glob(os.path.join(outdir, "g*_k*_s*.json")):
        with open(fn) as f:
            rows.append(json.load(f))
    for r in rows:                                   # results written before the variants existed
        r.setdefault("variant", "")
        r.setdefault("lam", 0.0)
        r.setdefault("efficiency_mech_truth", float("nan"))
        r.setdefault("eps_local_abs", float("nan"))
        r.setdefault("eps_regional_abs", float("nan"))
    rows.sort(key=lambda r: (r["variant"].replace(f"_lam{r['lam']:g}", "") if r["lam"] else r["variant"],
                             r["lam"], r["kappa"], r["seed"], r["g"]))
    vw = max([16] + [len(r["variant"]) for r in rows])
    print(f"\n{outdir}: {len(rows)} equilibria")
    print(f"{'variant':>{vw}} {'kappa':>5} {'seed':>4} {'g':>2} {'effic.':>6} {'eff.mt':>6} {'Wfb/cell':>8} "
          f"{'Weq/cell':>8} {'rev/cell':>8} {'vcg/cell':>8} {'regA.eq':>7} {'regA.fb':>7} {'b/v loc':>7} "
          f"{'b/v reg':>7} {'eps_l':>8} {'eps_r':>8} {'it':>3} {'min':>5}")
    for r in rows:
        wfb = r["welfare_fb_per_cell"]
        print(f"{r['variant'] or '-':>{vw}} {r['kappa']:>5.2f} {r['seed']:>4} {r['g']:>2} "
              f"{r['efficiency']:>6.3f} {r['efficiency_mech_truth']:>6.3f} "
              f"{wfb:>8.4f} {r['welfare_eq_per_cell']:>8.4f} "
              f"{r['revenue_eq_over_fb'] * wfb:>8.4f} {r['revenue_vcg_over_fb'] * wfb:>8.4f} "
              f"{r['regional_area_eq']:>7.3f} {r['regional_area_fb']:>7.3f} "
              f"{r['bid_over_value_local']:>7.3f} {r['bid_over_value_regional']:>7.3f} "
              f"{r['eps_local_abs']:>8.1e} {r['eps_regional_abs']:>8.1e} {r['iters']:>3} "
              f"{(r['seconds_learn'] + r['seconds_eval']) / 60:>5.1f}")
    print("\neffic. = equilibrium welfare / first-best welfare (same value draws); eff.mt = the same for"
          "\nthe mechanism's allocation at truthful bids (1 for the default mechanism); Wfb, Weq, rev"
          "\n(pay-as-bid revenue), vcg (VCG revenue) per cell; regA = share of the map held by regionals"
          "\n(equilibrium / first best); b/v = mean bid over mean value; eps = ex-ante utility loss against"
          "\na best response in units of the class' mean value.")
    if rows:
        with open(os.path.join(outdir, "table.json"), "w") as f:
            json.dump([{k: v for k, v in r.items() if k != "history"} for r in rows], f, indent=1)


# ================================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def learn(s):
        for name, typ, default, hlp in LEARN_ARGS:
            s.add_argument(f"--{name}", type=typ, default=default, help=hlp)

    default_dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    s = sub.add_parser("check")
    learn(s)
    s.add_argument("--device", default=default_dev)
    s.set_defaults(fn=cmd_check)

    s = sub.add_parser("check2")
    learn(s)
    s.add_argument("--device", default="cpu")
    s.set_defaults(fn=cmd_check2)

    s = sub.add_parser("run")
    learn(s)
    s.add_argument("--preset", default="W8")
    s.add_argument("--g", type=int, required=True)
    s.add_argument("--kappa", type=float, required=True)
    s.add_argument("--seed", type=int, default=0, help="seed of the economy (positions)")
    s.add_argument("--device", default=default_dev)
    s.add_argument("--outdir", default=None)
    s.set_defaults(fn=cmd_run)

    s = sub.add_parser("sweep")
    learn(s)
    s.add_argument("--preset", default="W8")
    s.add_argument("--gs", default=None, help="default: all granularities of the preset")
    s.add_argument("--kappas", default="0,0.25,0.5,1")
    s.add_argument("--seeds", default="0")
    s.add_argument("--lams", default=None, help="comma separated lam values (default: --lam)")
    s.add_argument("--devices", default=default_dev, help="comma separated, one job per device")
    s.add_argument("--outdir", default=None)
    s.add_argument("--reclaim", action="store_true", help="ignore claim files left by a killed run")
    s.set_defaults(fn=cmd_sweep)

    s = sub.add_parser("table")
    s.add_argument("--preset", default="W8")
    s.add_argument("--outdir", default=None)
    s.set_defaults(fn=cmd_table)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
