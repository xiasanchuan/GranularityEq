#!/usr/bin/env python3
"""
Gurobi baseline for the batched exact WDP (paper, Appendix C).

For n_inst bid profiles of a preset economy (default W12, g = 1, kappa = 0.5):
  1. solves every WDP with Gurobi from scratch (MIP: one set-packing constraint per cell,
     interference linearised with y_uv >= x_u + x_v - 1) and records the time per instance;
  2. solves the same instances with the GPU sweep in float64 and compares the optimal welfare and
     the winner sets (correctness check at full scale);
  3. for the first n_crit instances, computes every variable's critical bid with Gurobi
     (one extra solve per variable, with x_v fixed to the state it does not take at the optimum)
     and compares it with the sweep; this is what one equilibrium sample needs;
  4. measures the GPU throughput (float32) on the same economy, welfare only (mode 0) and with
     critical bids and borne interference (mode 2, what the equilibrium code uses).

Bids: truthful values; --local_scale multiplies the local bids (e.g. 0.4 mimics the equilibrium
bids of the interference-aware auction, 0.01 those of the blind auction).

  python ge_gurobi_baseline.py --preset W12 --g 1 --kappa 0.5 --n_inst 100 --n_crit 3 --device cuda:0

Requires: gurobipy (licence), torch, numpy, scipy; ge_model.py, ge_tropical.py, ge_bench.py in the
same folder.
"""
import argparse
import json
import os
import socket
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ge_bench import PRESETS, auto_batch, mem_budget, time_mode  # noqa: E402
from ge_model import build_model, make_economy  # noqa: E402
from ge_tropical import TropicalWDP, group_bids, sample_values  # noqa: E402


# ================================================================================ Gurobi model
def var_cells(econ, md):
    """Cell sets of the model variables (cell index = column * W + row), rebuilt from the
    economy: a licence variable from the home cell of one of its locals, a regional variable from
    its columns."""
    W, g, ell = econ["W"], md.g, econ["ell"]
    cells = []
    for k in range(md.n_lv):
        b = int(md.members[k, 0])          # slot 0 is always a real local of this licence
        r0 = (int(econ["loc_row"][b]) // g) * g
        c0 = (int(econ["loc_col"][b]) // g) * g
        cells.append([(c0 + dc) * W + (r0 + dr) for dc in range(g) for dr in range(g)])
    for a in econ["reg_start"]:
        cells.append(list(range(int(a) * W, (int(a) + ell) * W)))
    return cells


class GurobiWDP:
    """The interference-aware WDP of ge_model.Model as a MIP.  The model is built once; each
    instance only changes the objective coefficients of the x variables."""

    def __init__(self, econ, md, threads):
        import gurobipy as gp
        from gurobipy import GRB
        self.GRB = GRB
        self.version = ".".join(str(t) for t in gp.gurobi.version())
        self.env = gp.Env(empty=True)
        self.env.setParam("OutputFlag", 0)
        self.env.start()
        mdl = gp.Model(env=self.env)
        mdl.Params.MIPGap = 0.0
        mdl.Params.MIPGapAbs = 0.0
        mdl.Params.Threads = int(threads)
        mdl.ModelSense = GRB.MAXIMIZE
        n = md.n_var
        xl = [mdl.addVar(vtype=GRB.BINARY, name=f"x{v}") for v in range(n)]

        cells = var_cells(econ, md)
        if [len(c) for c in cells] != [int(c) for c in md.var_cells]:
            raise RuntimeError("cell sets do not match ge_model (var_cells)")
        cover = {}
        for v, cs in enumerate(cells):
            for c in cs:
                cover.setdefault(c, []).append(v)
        seen = set()
        n_pack = 0
        for vs in cover.values():
            key = tuple(sorted(vs))
            if len(key) > 1 and key not in seen:
                seen.add(key)
                mdl.addConstr(gp.quicksum(xl[v] for v in key) <= 1)
                n_pack += 1
        # pairs with a hard conflict that do not share a cell cannot exist; check it
        for (u, v), (hard, _) in md.pairs.items():
            if hard[1, 1] and not (set(cells[u]) & set(cells[v])):
                raise RuntimeError("hard conflict without a shared cell")

        c = 2.0 * md.kappa * md.u0
        n_int = 0
        if c > 0.0:
            for (u, v), (hard, nsh) in md.pairs.items():
                if not hard[1, 1] and nsh[1, 1] > 0:
                    y = mdl.addVar(lb=0.0, ub=1.0, obj=-c * int(nsh[1, 1]))
                    mdl.addConstr(y >= xl[u] + xl[v] - 1)
                    n_int += 1
        mdl.update()
        self.mdl, self.xl = mdl, xl
        self.size = dict(n_x=n, n_y=n_int, n_packing=n_pack, n_constr=mdl.NumConstrs)

    def solve(self, u, cold=True, fix=None):
        """u: (n_var,) weights.  fix=(v, s) fixes x_v = s.  Returns W, x (bool), wall s, Runtime s."""
        mdl = self.mdl
        if cold:
            mdl.reset()
        mdl.setAttr("Obj", self.xl, [float(t) for t in u])
        if fix is not None:
            v, s = fix
            self.xl[v].LB = float(s)
            self.xl[v].UB = float(s)
        t0 = time.perf_counter()
        mdl.optimize()
        wall = time.perf_counter() - t0
        status, rt = mdl.Status, mdl.Runtime
        W = float(mdl.ObjVal) if status == self.GRB.OPTIMAL else float("nan")
        x = (np.array(mdl.getAttr("X", self.xl)) > 0.5) if status == self.GRB.OPTIMAL else None
        if fix is not None:
            self.xl[fix[0]].LB = 0.0
            self.xl[fix[0]].UB = 1.0
        if status != self.GRB.OPTIMAL:
            raise RuntimeError(f"Gurobi status {status}")
        return W, x, wall, rt


# ================================================================================ main
def summary(a):
    a = np.asarray(a, np.float64)
    return dict(mean=float(a.mean()), median=float(np.median(a)), min=float(a.min()),
                max=float(a.max()), total=float(a.sum()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--preset", default="W12", choices=sorted(PRESETS))
    ap.add_argument("--g", type=int, default=1)
    ap.add_argument("--kappa", type=float, default=0.5)
    ap.add_argument("--rho", type=float, default=1.0)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0, help="economy seed (as in the paper)")
    ap.add_argument("--value_seed", type=int, default=777, help="seed of the bid profiles")
    ap.add_argument("--n_inst", type=int, default=100, help="instances solved by Gurobi")
    ap.add_argument("--n_crit", type=int, default=3, help="instances with all critical bids by Gurobi")
    ap.add_argument("--local_scale", type=float, default=1.0, help="multiplies the local bids")
    ap.add_argument("--threads", type=int, default=0, help="Gurobi threads (0 = all cores)")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--min_time", type=float, default=5.0, help="seconds of GPU timing per mode")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    dev = torch.device(a.device)
    host = socket.gethostname()
    p = PRESETS[a.preset]
    econ = make_economy(p["W"], p["N"], rho=a.rho, ell=p["ell"], stride=p["stride"],
                        alpha=a.alpha, seed=a.seed)
    md = build_model(econ, a.g, a.kappa)
    m = econ["n_local"]
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"

    vals = sample_values(econ, a.n_inst, seed=a.value_seed, dtype=torch.float64)    # CPU, float64
    vals[:, :m] *= a.local_scale

    # ---- GPU sweep in float64 on the same instances (reference for the comparison) ----------
    sv64 = TropicalWDP(md, dev, torch.float64)
    u64, _ = group_bids(sv64, vals.to(dev, torch.float64))
    B64 = max(1, min(a.n_inst, auto_batch(sv64.stats, 1, 8, mem_budget(dev, 0.5), 1 << 16)))
    Wt, pt, wt = [], [], []
    for lo in range(0, a.n_inst, B64):
        o = sv64.solve(u64[lo:lo + B64], 1)
        Wt.append(o["W"].cpu().numpy())
        pt.append(o["p"].cpu().numpy())
        wt.append(o["win"].cpu().numpy())
    Wt, pt, wt = np.concatenate(Wt), np.concatenate(pt), np.concatenate(wt)
    un = u64.cpu().numpy()
    del sv64, u64
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # ---- Gurobi: welfare and winners, cold start per instance ---------------------------------
    gw = GurobiWDP(econ, md, a.threads)
    print(f"host={host}  gurobi={gw.version}  threads={a.threads or 'all'}  gpu={gpu}")
    print(f"{a.preset} g={a.g} kappa={a.kappa} local_scale={a.local_scale}: {md.n_bidders} bidders, "
          f"{md.n_var} x-variables, {gw.size['n_y']} interference variables, "
          f"{gw.size['n_constr']} constraints; sweep frontier 2^{sv64_log2(md)}")
    Wg, wall, rt, n_win_mis = [], [], [], 0
    for b in range(a.n_inst):
        W, x, t_wall, t_rt = gw.solve(un[b], cold=True)
        Wg.append(W)
        wall.append(t_wall)
        rt.append(t_rt)
        n_win_mis += int((x != wt[b]).sum())
        if b < 3 or (b + 1) % 20 == 0:
            print(f"  instance {b + 1:>4}/{a.n_inst}: Gurobi {t_wall:7.3f} s  "
                  f"|W - W_sweep| = {abs(W - Wt[b]):.2e}", flush=True)
    Wg = np.array(Wg)
    dW = np.abs(Wg - Wt)
    tolW = 1e-6 * max(1.0, float(np.abs(Wt).max()))

    # ---- Gurobi: all critical bids of a few instances ----------------------------------------
    crit_rows = []
    for b in range(min(a.n_crit, a.n_inst)):
        W0, x0, t0w, _ = gw.solve(un[b], cold=True)
        t_all = t0w
        p_g = np.empty(md.n_var)
        for v in range(md.n_var):
            s_other = 0 if x0[v] else 1
            Wv, _, tv, _ = gw.solve(un[b], cold=False, fix=(v, s_other))
            t_all += tv
            M1, M0 = (W0, Wv) if x0[v] else (Wv, W0)
            p_g[v] = M0 - (M1 - un[b][v])
        dp = float(np.abs(p_g - pt[b]).max())
        crit_rows.append(dict(instance=b, seconds=t_all, solves=md.n_var + 1, max_abs_dcrit=dp))
        print(f"  critical bids, instance {b + 1}: {md.n_var + 1} Gurobi solves, {t_all:.1f} s, "
              f"max |crit - crit_sweep| = {dp:.2e}", flush=True)

    # ---- GPU throughput, float32 ----------------------------------------------------------------
    gpu_rows = {}
    if dev.type == "cuda":
        sv32 = TropicalWDP(md, dev, torch.float32)
        for mode in (0, 2):
            torch.cuda.empty_cache()
            B = auto_batch(sv32.stats, mode, 4, mem_budget(dev, 0.5), 1 << 16)
            while B >= 1:
                try:
                    v32 = sample_values(econ, B, None, dev, torch.float32)
                    v32[:, :m] *= a.local_scale
                    dtb, _ = time_mode(sv32, v32, mode, a.min_time, dev)
                    gpu_rows[mode] = dict(batch=B, s_per_batch=dtb, inst_per_s=B / dtb)
                    del v32
                    break
                except RuntimeError as ex:
                    if "out of memory" not in str(ex).lower():
                        raise
                    B //= 2
                    torch.cuda.empty_cache()
        del sv32

    # ---- report -----------------------------------------------------------------------------
    gs = summary(wall)
    print("\n================ summary")
    print(f"correctness ({a.n_inst} instances): max |W_gurobi - W_sweep| = {dW.max():.2e} "
          f"({'OK' if dW.max() <= tolW else 'MISMATCH'}), winner mismatches = {n_win_mis}")
    print(f"Gurobi, welfare + winners: mean {gs['mean']:.3f} s, median {gs['median']:.3f} s, "
          f"max {gs['max']:.3f} s per instance  ->  {1.0 / gs['mean']:.2f} instances/s")
    if crit_rows:
        tc = np.mean([r["seconds"] for r in crit_rows])
        print(f"Gurobi, all critical bids: {tc:.1f} s per instance ({md.n_var + 1} solves, warm "
              f"start), max |crit diff| = {max(r['max_abs_dcrit'] for r in crit_rows):.2e}")
    for mode, r in gpu_rows.items():
        name = "welfare only" if mode == 0 else "critical bids + interference"
        print(f"GPU sweep, {name} (float32, batch {r['batch']}): {r['inst_per_s']:.3e} instances/s")
    if 0 in gpu_rows:
        print(f"speed-up, welfare only: {gpu_rows[0]['inst_per_s'] * gs['mean']:.3g}x")
    if 2 in gpu_rows and crit_rows:
        print(f"speed-up, critical bids: {gpu_rows[2]['inst_per_s'] * tc:.3g}x")

    res = dict(host=host, gpu=gpu, gurobi=gw.version, threads=a.threads, preset=a.preset, g=a.g,
               kappa=a.kappa, rho=a.rho, alpha=a.alpha, seed=a.seed, value_seed=a.value_seed,
               local_scale=a.local_scale, n_inst=a.n_inst, model_size=gw.size,
               n_bidders=md.n_bidders, max_abs_dW=float(dW.max()), winner_mismatches=n_win_mis,
               gurobi_wall=gs, gurobi_runtime=summary(rt), crit=crit_rows,
               gpu_throughput={str(k): v for k, v in gpu_rows.items()})
    out = a.out or os.path.join("bench_out", f"gurobi_{a.preset}_g{a.g}_k{a.kappa:g}_"
                                             f"s{a.local_scale:g}_{host}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"wrote {out}")


def sv64_log2(md):
    from ge_tropical import plan_stats
    return f"{plan_stats(md)['log2_maxA']:.0f}"


if __name__ == "__main__":
    main()
