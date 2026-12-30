#!/usr/bin/env python3
"""
Step 0 / step 1 of the granularity-equilibrium project: widths, correctness, GPU throughput,
and the first economic output (first-best welfare and VCG revenue across granularities).

  python ge_bench.py widths                         # CPU, seconds: contraction widths and work
  python ge_bench.py selftest --device cuda:0       # exactness vs brute force (must pass first)
  python ge_bench.py selftest --device cuda:0 --gurobi     # + larger instances vs Gurobi
  python ge_bench.py bench --device cuda:0 --presets W4,W8,W12
  python ge_bench.py econ  --device cuda:0 --preset W8 --kappas 0,0.25,0.5,1 --samples 20000

Presets: W rows x N columns, regions of ell columns every stride columns, granularities gs.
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
from ge_model import U0_DEFAULT, build_model, make_economy  # noqa: E402
from ge_tropical import (BruteEconomy, TropicalWDP, group_bids, plan_stats,  # noqa: E402
                         sample_values, solve_economy)

PRESETS = {
    "W4":  dict(W=4,  N=32, ell=8,  stride=4,  gs=(1, 2, 4)),
    "W8":  dict(W=8,  N=32, ell=8,  stride=4,  gs=(1, 2, 4)),
    "W10": dict(W=10, N=60, ell=20, stride=10, gs=(1, 2, 5, 10)),
    "W12": dict(W=12, N=72, ell=24, stride=12, gs=(1, 2, 3, 4, 6, 12)),
    "W14": dict(W=14, N=84, ell=28, stride=14, gs=(1, 2, 7, 14)),
    "W16": dict(W=16, N=32, ell=16, stride=8,  gs=(1, 2, 4, 8)),
}
MODE_NAME = {0: "welfare", 1: "+critical", 2: "+interference"}


# ================================================================================ helpers
def sync(dev):
    if dev.type == "cuda":
        torch.cuda.synchronize(dev)


def mem_budget(dev, frac):
    if dev.type == "cuda":
        free, _ = torch.cuda.mem_get_info(dev)
        return frac * free
    return frac * 16e9


def bytes_per_instance(stats, mode, itemsize):
    """Rough peak memory of one instance: stored backward messages + ~4 live work tensors."""
    return itemsize * ((stats["store"] if mode else 0) + 4 * stats["maxA"]) + 128 * stats["n_var"]


def auto_batch(stats, mode, itemsize, budget, bmax):
    return int(max(0, min(bmax, budget // bytes_per_instance(stats, mode, itemsize))))


def is_oom(ex):
    return "out of memory" in str(ex).lower()


def econ_of(p, rho, alpha, seed):
    return make_economy(p["W"], p["N"], rho=rho, ell=p["ell"], stride=p["stride"],
                        alpha=alpha, seed=seed)


def dtype_of(name):
    return torch.float64 if name == "float64" else torch.float32


# ================================================================================ widths
def cmd_widths(a):
    names = a.presets.split(",")
    print(f"{'preset':>6} {'W':>3} {'N':>3} {'g':>3} {'bidders':>7} {'licences':>8} {'vars':>5} "
          f"{'log2(maxA)':>10} {'work/solve':>11} {'MB/inst':>8} {'B@40GB':>7}")
    rows = []
    for nm in names:
        p = PRESETS[nm]
        econ = econ_of(p, a.rho, a.alpha, a.seed)
        for g in p["gs"]:
            md = build_model(econ, g, 0.5)
            st = plan_stats(md)
            per = bytes_per_instance(st, 2, 4)
            rows.append({**md.meta, **st, "preset": nm, "bytes_per_instance": per})
            print(f"{nm:>6} {p['W']:>3} {p['N']:>3} {g:>3} {md.n_bidders:>7} "
                  f"{md.meta['n_licences']:>8} {md.n_var:>5} {st['log2_maxA']:>10.1f} "
                  f"{st['work']:>11.3e} {per / 1e6:>8.2f} {int(40e9 // per):>7}")
    print("\nwork/solve = table entries touched by ONE sweep (mode 0 does 1 sweep, modes 1-2 do 2"
          "\nsweeps plus the max-marginal reductions).  MB/inst: float32, modes 1-2.")
    if a.out:
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(rows, f, indent=1)


# ================================================================================ selftest
SELF_CASES = [
    dict(W=2, N=4, rho=1.0, ell=2, stride=1, gs=(1,)),          # overlapping regions
    dict(W=2, N=6, rho=1.0, ell=2, stride=2, gs=(1, 2)),        # touching regions
    dict(W=4, N=4, rho=0.75, ell=2, stride=2, gs=(1, 2)),       # empty cells
    dict(W=4, N=4, rho=0.8, ell=4, stride=4, gs=(1, 2, 4)),     # one regional, coarse licences
    dict(W=3, N=6, rho=0.7, ell=3, stride=3, gs=(1, 3)),
    dict(W=2, N=8, rho=0.8, ell=4, stride=2, gs=(1, 2)),        # overlapping + touching
    dict(W=4, N=4, rho=1.0, ell=0, stride=1, gs=(1, 2, 4)),     # no regionals
]


def gurobi_W(md, u_row):
    """Optimal welfare of the (binary) model by Gurobi; u_row: (n_var,) weights."""
    import gurobipy as gp
    from gurobipy import GRB
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    mdl = gp.Model(env=env)
    mdl.Params.MIPGap = 0.0
    mdl.Params.Threads = 4
    x = mdl.addVars(md.n_var, vtype=GRB.BINARY)
    obj = gp.quicksum(float(u_row[v]) * x[v] for v in range(md.n_var))
    c = 2.0 * md.kappa * md.u0
    for (u, v), (hard, nsh) in md.pairs.items():
        if hard[1, 1]:
            mdl.addConstr(x[u] + x[v] <= 1)
        elif nsh[1, 1] > 0 and c > 0:
            y = mdl.addVar(lb=0.0, ub=1.0)
            mdl.addConstr(y >= x[u] + x[v] - 1)
            obj = obj - c * int(nsh[1, 1]) * y
    mdl.setObjective(obj, GRB.MAXIMIZE)
    mdl.optimize()
    return float(mdl.ObjVal)


def cmd_selftest(a):
    dev = torch.device(a.device)
    ok = True
    worst = {}
    n_eval = 0
    t0 = time.perf_counter()
    for ci, case in enumerate(SELF_CASES):
        for seed in (0, 1):
            econ = make_economy(case["W"], case["N"], rho=case["rho"], ell=case["ell"],
                                stride=case["stride"], alpha=1.0, seed=seed)
            if econ["n_bidders"] > 20:
                continue
            vals = sample_values(econ, a.n_draws, seed=100 + 7 * ci + seed, dtype=torch.float64)
            for g in case["gs"]:
                brute = BruteEconomy(econ, g)
                for kappa in (0.0, 0.4, 1.5):
                    md = build_model(econ, g, kappa)
                    ref = [brute.eval(vals[b].numpy(), kappa, md.u0) for b in range(a.n_draws)]
                    rW = np.array([r[0] for r in ref])
                    rc = np.stack([r[1] for r in ref])
                    re = np.stack([r[2] for r in ref])
                    rw = np.stack([r[3] for r in ref])
                    for dname in ("float64", "float32"):
                        dt = dtype_of(dname)
                        sv = TropicalWDP(md, dev, dt)
                        o2 = solve_economy(sv, vals.to(dev, dt), 2)
                        o1 = solve_economy(sv, vals.to(dev, dt), 1)
                        o0 = solve_economy(sv, vals.to(dev, dt), 0)
                        d = dict(
                            W=np.abs(o2["W"].double().cpu().numpy() - rW).max(),
                            W_mode0=np.abs(o0["W"].double().cpu().numpy() - rW).max(),
                            crit=np.abs(o2["crit"].double().cpu().numpy() - rc).max(),
                            crit_mode1=(o1["crit"] - o2["crit"]).abs().max().item(),
                            e=np.abs(o2["e"].double().cpu().numpy() - re).max(),
                            win=float((o2["win"].cpu().numpy() != rw).sum()),
                            cons=o2["cons"].item())
                        tol = 1e-8 if dname == "float64" else 5e-3
                        bad = [k for k, v in d.items() if v > tol and not (dname == "float32" and k in ("win", "e"))]
                        for k, v in d.items():
                            worst[(dname, k)] = max(worst.get((dname, k), 0.0), float(v))
                        n_eval += 1
                        if bad:
                            ok = False
                            print(f"MISMATCH case={case} seed={seed} g={g} kappa={kappa} {dname}: "
                                  + ", ".join(f"{k}={d[k]:.3e}" for k in bad))
    print(f"\nbrute-force comparison: {n_eval} (economy, g, kappa, dtype) combinations x "
          f"{a.n_draws} draws, {time.perf_counter() - t0:.1f} s on {dev}")
    for dname in ("float64", "float32"):
        print(f"  {dname}: " + "  ".join(f"max|d {k}|={worst.get((dname, k), 0.0):.2e}"
                                         for k in ("W", "W_mode0", "crit", "crit_mode1", "e", "win", "cons")))
    print("  (float32: 'win' and 'e' can differ from the reference only at numerical near-ties; "
          "the float64 rows must be exact)")

    if a.gurobi:
        try:
            import gurobipy  # noqa: F401
        except ImportError:
            print("gurobipy not available: skipping the Gurobi comparison")
        else:
            p = dict(W=8, N=16, ell=8, stride=4)
            econ = econ_of(p, 1.0, 1.0, 3)
            vals = sample_values(econ, a.n_gurobi, seed=5, dtype=torch.float64)
            dmax = 0.0
            for g in (1, 2, 4):
                for kappa in (0.0, 0.5, 1.5):
                    md = build_model(econ, g, kappa)
                    sv = TropicalWDP(md, dev, torch.float64)
                    u, _ = group_bids(sv, vals.to(dev, torch.float64))
                    Wt = sv.solve(u, 0)["W"].cpu().numpy()
                    un = u.cpu().numpy()
                    Wg = np.array([gurobi_W(md, un[b]) for b in range(a.n_gurobi)])
                    dmax = max(dmax, float(np.abs(Wt - Wg).max()))
            good = dmax < 1e-6
            ok = ok and good
            print(f"Gurobi comparison (W=8, N=16, g in 1,2,4, {a.n_gurobi} draws each): "
                  f"max |W - W_gurobi| = {dmax:.2e}  {'OK' if good else 'MISMATCH'}")

    print("\nSELFTEST PASSED" if ok else "\nSELFTEST FAILED")
    sys.exit(0 if ok else 1)


# ================================================================================ bench
def time_mode(sv, vals, mode, min_time, dev):
    out = solve_economy(sv, vals, mode)                 # warm-up
    sync(dev)
    n, t0 = 0, time.perf_counter()
    while True:
        out = solve_economy(sv, vals, mode)
        sync(dev)
        n += 1
        el = time.perf_counter() - t0
        if (el >= min_time and n >= 2) or n >= 50:
            break
    return el / n, out


def cmd_bench(a):
    dev = torch.device(a.device)
    dt = dtype_of(a.dtype)
    itemsize = 8 if a.dtype == "float64" else 4
    gpu = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    host = socket.gethostname()
    print(f"host={host} device={dev} ({gpu}) dtype={a.dtype} torch={torch.__version__}")
    print(f"{'preset':>6} {'g':>3} {'bidders':>7} {'log2A':>6} {'mode':>13} {'B':>7} "
          f"{'ms/batch':>9} {'inst/s':>10} {'entries/s':>10} {'peakGB':>7} {'cons':>8}")
    rows = []
    for nm in a.presets.split(","):
        p = PRESETS[nm]
        econ = econ_of(p, a.rho, a.alpha, a.seed)
        gs = [int(s) for s in a.gs.split(",")] if a.gs else p["gs"]
        for g in gs:
            md = build_model(econ, g, a.kappa)
            sv = TropicalWDP(md, dev, dt)
            st = sv.stats
            for mode in (0, 1, 2):
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
                B = auto_batch(st, mode, itemsize, mem_budget(dev, a.mem_frac), a.bmax)
                row = dict(host=host, gpu=gpu, dtype=a.dtype, preset=nm, g=g, mode=mode,
                           n_bidders=md.n_bidders, **st)
                while B >= 1:
                    try:
                        if dev.type == "cuda":
                            torch.cuda.empty_cache()
                            torch.cuda.reset_peak_memory_stats(dev)
                        vals = sample_values(econ, B, None, dev, dt)
                        dtb, out = time_mode(sv, vals, mode, a.min_time, dev)
                        peak = torch.cuda.max_memory_allocated(dev) / 1e9 if dev.type == "cuda" else 0.0
                        cons = out["cons"].item() if mode else 0.0
                        del out, vals
                        row.update(B=B, s_per_batch=dtb, inst_per_s=B / dtb,
                                   entries_per_s=B * st["work"] / dtb, peak_GB=peak, cons=cons)
                        print(f"{nm:>6} {g:>3} {md.n_bidders:>7} {st['log2_maxA']:>6.1f} "
                              f"{MODE_NAME[mode]:>13} {B:>7} {1e3 * dtb:>9.1f} {B / dtb:>10.3e} "
                              f"{B * st['work'] / dtb:>10.3e} {peak:>7.1f} {cons:>8.1e}", flush=True)
                        break
                    except RuntimeError as ex:
                        if not is_oom(ex):
                            raise
                        B //= 2
                if B < 1:
                    row.update(B=0, skipped="does not fit in memory")
                    print(f"{nm:>6} {g:>3} {md.n_bidders:>7} {st['log2_maxA']:>6.1f} "
                          f"{MODE_NAME[mode]:>13}  -- does not fit in memory --", flush=True)
                rows.append(row)
            del sv
    out = a.out or os.path.join("bench_out", f"bench_{host}_{str(dev).replace(':', '')}_{a.dtype}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"\nentries/s = B * (work of one sweep) / time: comparable across presets and modes."
          f"\nwrote {out}")


# ================================================================================ econ
def cmd_econ(a):
    """Truthful bids: first-best welfare (= VCG outcome) across granularities and kappa, on the
    SAME value draws.  Finer licences can only enlarge the feasible set, so the first-best welfare
    must be monotone in fineness sample by sample for nested granularities (checked)."""
    dev = torch.device(a.device)
    dt = dtype_of(a.dtype)
    itemsize = 8 if a.dtype == "float64" else 4
    p = PRESETS[a.preset]
    econ = econ_of(p, a.rho, a.alpha, a.seed)
    gs = [int(s) for s in a.gs.split(",")] if a.gs else list(p["gs"])
    kappas = [float(s) for s in a.kappas.split(",")]
    m, nb = econ["n_local"], econ["n_bidders"]
    cells = econ["W"] * econ["N"]
    vals_all = sample_values(econ, a.samples, seed=a.seed + 1000, dtype=torch.float64)   # CPU
    reg_area = float(econ["W"] * econ["ell"])
    print(f"preset={a.preset} W={econ['W']} N={econ['N']} locals={m} regionals={nb - m} "
          f"samples={a.samples} device={dev} dtype={a.dtype}")
    print(f"{'kappa':>6} {'g':>3} {'welfare/cell':>12} {'loc.win':>8} {'reg.win':>8} "
          f"{'reg.area':>8} {'interf/gross':>12} {'VCGrev/W':>9} {'sold':>6} {'monotone':>9} {'s':>7}")
    rows = []
    for kappa in kappas:
        Wg = {}
        for g in sorted(gs, reverse=True):              # coarse first: the monotonicity check
            md = build_model(econ, g, kappa)            # of g needs every coarser multiple of g
            sv = TropicalWDP(md, dev, dt)
            B = max(1, auto_batch(sv.stats, 2, itemsize, mem_budget(dev, a.mem_frac), a.bmax))
            acc = dict(W=0.0, nl=0.0, nr=0.0, gross=0.0, interf=0.0, rev=0.0, cons=0.0)
            Ws = []
            t0 = time.perf_counter()
            lo = 0
            while lo < a.samples:
                v = vals_all[lo:lo + B].to(dev, dt)
                try:
                    o = solve_economy(sv, v, 2)
                except RuntimeError as ex:
                    if not is_oom(ex) or B == 1:
                        raise
                    B = max(1, B // 2)
                    if dev.type == "cuda":
                        torch.cuda.empty_cache()
                    continue
                w = o["win"].to(dt)
                Ws.append(o["W"].double().cpu())
                acc["W"] += o["W"].double().sum().item()
                acc["nl"] += w[:, :m].sum().item()
                acc["nr"] += w[:, m:].sum().item()
                acc["gross"] += (w * v).double().sum().item()
                acc["interf"] += (w * o["e"]).double().sum().item()
                acc["rev"] += (w * (o["crit"] - o["e"])).double().sum().item()
                acc["cons"] = max(acc["cons"], o["cons"].item())
                lo += v.shape[0]
            sync(dev)
            el = time.perf_counter() - t0
            Wg[g] = torch.cat(Ws)
            mono = "-"
            viol = 0.0
            coarser = [h for h in gs if h > g and h % g == 0 and h in Wg]
            if coarser:
                tol = 1e-9 if a.dtype == "float64" else 1e-3 * max(1.0, Wg[g].abs().max().item())
                viol = max(float((Wg[h] - Wg[g]).max().item()) for h in coarser)
                mono = "OK" if viol <= tol else "VIOLATED"
            S = float(a.samples)
            sold = (acc["nl"] * md.g * md.g + acc["nr"] * reg_area) / (S * cells)
            row = dict(preset=a.preset, kappa=kappa, g=g, samples=a.samples,
                       welfare_per_cell=acc["W"] / (S * cells), local_winners=acc["nl"] / S,
                       regional_winners=acc["nr"] / S,
                       regional_area_share=acc["nr"] * reg_area / (S * cells),
                       interference_over_gross=acc["interf"] / max(acc["gross"], 1e-300),
                       vcg_revenue_over_welfare=acc["rev"] / max(acc["W"], 1e-300),
                       area_sold=sold, monotone=mono, max_violation=viol, cons=acc["cons"],
                       seconds=el, batch=B, **sv.stats)
            rows.append(row)
            print(f"{kappa:>6.2f} {g:>3} {row['welfare_per_cell']:>12.5f} {row['local_winners']:>8.2f} "
                  f"{row['regional_winners']:>8.3f} {row['regional_area_share']:>8.3f} "
                  f"{row['interference_over_gross']:>12.4f} {row['vcg_revenue_over_welfare']:>9.4f} "
                  f"{sold:>6.3f} {mono:>9} {el:>7.1f}", flush=True)
            del sv
        flags = [f"g={r['g']}:{r['monotone']}" for r in rows if r["kappa"] == kappa]
        print(f"       first-best monotone in fineness (kappa={kappa}): " + "  ".join(flags))
    out = a.out or os.path.join("bench_out", f"econ_{a.preset}_{a.dtype}.json")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    print(f"\nColumns: welfare/cell = first-best welfare per cell; reg.area = share of the map held "
          f"by regionals;\ninterf/gross = interference losses / gross value of the winners; "
          f"VCGrev/W = VCG revenue / welfare;\nsold = share of the map covered by a winning licence."
          f"\nwrote {out}")


# ================================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(s, device=True):
        s.add_argument("--rho", type=float, default=1.0, help="share of cells with a local bidder")
        s.add_argument("--alpha", type=float, default=1.0, help="regional value scale")
        s.add_argument("--seed", type=int, default=0)
        s.add_argument("--out", default=None)
        if device:
            s.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
            s.add_argument("--dtype", default="float32", choices=("float32", "float64"))
            s.add_argument("--mem_frac", type=float, default=0.5, help="share of free GPU memory to use")
            s.add_argument("--bmax", type=int, default=1 << 16, help="largest batch")

    s = sub.add_parser("widths")
    common(s, device=False)
    s.add_argument("--presets", default="W4,W8,W10,W12,W14,W16")
    s.set_defaults(fn=cmd_widths)

    s = sub.add_parser("selftest")
    s.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    s.add_argument("--n_draws", type=int, default=4)
    s.add_argument("--gurobi", action="store_true")
    s.add_argument("--n_gurobi", type=int, default=20)
    s.set_defaults(fn=cmd_selftest)

    s = sub.add_parser("bench")
    common(s)
    s.add_argument("--presets", default="W4,W8,W12")
    s.add_argument("--gs", default=None, help="override the preset's granularities, e.g. 1,2")
    s.add_argument("--kappa", type=float, default=0.5)
    s.add_argument("--min_time", type=float, default=5.0, help="seconds of timing per row")
    s.set_defaults(fn=cmd_bench)

    s = sub.add_parser("econ")
    common(s)
    s.add_argument("--preset", default="W8")
    s.add_argument("--gs", default=None)
    s.add_argument("--kappas", default="0,0.25,0.5,1")
    s.add_argument("--samples", type=int, default=20000)
    s.set_defaults(fn=cmd_econ)

    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
