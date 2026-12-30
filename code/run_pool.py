#!/usr/bin/env python3
"""
Job pool: every job of a plan in ONE list; one worker per GPU pulls the next job.
Run the same command on several machines that share this directory; jobs are claimed with
<tag>.claim files (O_EXCL), finished jobs (<tag>.json) are skipped, so nothing runs twice.

  PU1:  python run_pool.py --plan step4 --devices cuda:0,cuda:1,cuda:2,cuda:3
  PU3:  python run_pool.py --plan step4 --devices cuda:0,cuda:1
  python run_pool.py --plan step4 --list      # show the jobs and their state, run nothing
  python run_pool.py --plan step4 --reclaim ...   # also take jobs whose .claim was left by a killed run

Plans
  step3  mechanism tests (blind WDP, no local-local interference, reserve, small kappa) and the
         first lambda sweep                                   -> eq_out/W8_lam, eq_out/W8_mech
  step4  (A) equilibrium selection and learning noise: other learning seeds, other initial
             strategies                                       -> eq_out/W8_rep
         (B) fine lambda grid at g = 2, 4 (g = 1 does not depend on lambda; its baseline is in
             eq_out/W8_lam)                                   -> eq_out/W8_lam  (same settings)
         (C) regional strength alpha = 0.75, 1.5             -> eq_out/W8_alpha
         (D) rho = 0.5 (random positions), economies 0 and 1 -> eq_out/W8_rho
  step5  (A) equilibrium selection with 300 iterations from init = 0, 0.5 and 1 (truthful)
                                                              -> eq_out/W8_sel
         (B) n-scaling of the threshold problem: 1 x n strip of n locals and one global bidder
             (preset CHAIN<n>), n = 2 ... 128, kappa = 0 ... 2, interference-aware and -blind WDP
                                                              -> eq_out/CHAIN/n<nnn>
  step6  (A) W12 main experiment: g = 1, 2, 3, 4, 6, 12; kappa = 0 ... 1; lambda grid at g >= 2;
             interference-blind WDP and no local-local interference as controls  -> eq_out/W12
         (B) chain economies again with a 2000-cell bid grid and 300 iterations
                                                              -> eq_out/CHAIN_fine/n<nnn>
  step7  chain economies in the strong-interference regime (kappa = 4, 8; aware and blind) and
         with a weaker / stronger global bidder (alpha = 0.5, 2 at kappa = 1, 8; n >= 32)
                                                              -> eq_out/CHAIN_fine/n<nnn>
  step8  all chain economies again (kappa = 0 ... 8, aware and blind, alpha variants), evaluated at
         the average of the last 100 of 300 iterates          -> eq_out/CHAIN_avg/n<nnn>

When its own queue is empty a machine waits until no job of the plan is still claimed by the
other machine, then prints the tables and the jobs that are missing (failed).
"""
import argparse
import os
import queue
import socket
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from ge_equilibrium import job_tag  # noqa: E402

GE = os.path.join(HERE, "ge_equilibrium.py")
PRESET = "W8"
LEARN = dict(iters=100, eta_min=0.02)             # same learning settings for every job
DEFAULTS = dict(lam=0.0, wdp="aware", local_local=1, reserve_kappa=0.0,
                alpha=1.0, rho=1.0, init=1.0, seed_learn=0, avg_last=0)
KAPPAS = (0.0, 0.25, 0.5, 1.0)


class Plan:
    """A job is (outdir, g, kappa, seed, variant dict, preset, learning settings)."""

    def __init__(self):
        self.jobs = []

    def add(self, outdir, g, kappa, seed=0, preset=PRESET, learn=None, **var):
        v = dict(DEFAULTS)
        bad = set(var) - set(v)
        if bad:
            raise KeyError(f"unknown variant keys {bad}")
        v.update(var)
        lr = dict(LEARN)
        lr.update(learn or {})
        self.jobs.append((outdir, int(g), float(kappa), int(seed), v, preset, lr))


def plan_step3():
    p = Plan()
    lam_dir, mech = os.path.join("eq_out", "W8_lam"), os.path.join("eq_out", "W8_mech")
    for k in (0.25, 0.5, 1.0):
        p.add(mech, 1, k, wdp="blind")
    for k in KAPPAS:
        p.add(lam_dir, 1, k)
    for k in (0.25, 0.5, 1.0):
        p.add(mech, 1, k, local_local=0)
    for r in (0.125, 0.25, 0.5):
        p.add(mech, 1, 0.0, reserve_kappa=r)
    for k in (0.02, 0.05, 0.1):
        p.add(mech, 1, k)
    for g in (2, 4):
        for k in (0.25, 0.5, 1.0):
            p.add(mech, g, k, wdp="blind")
            p.add(mech, g, k, local_local=0)
        for k in KAPPAS:
            for lam in (0.0, 0.05, 0.1, 0.2, 0.35, 0.5):
                p.add(lam_dir, g, k, lam=lam)
    return p.jobs


def plan_step4():
    p = Plan()
    rep = os.path.join("eq_out", "W8_rep")
    lam_dir = os.path.join("eq_out", "W8_lam")
    adir = os.path.join("eq_out", "W8_alpha")
    rdir = os.path.join("eq_out", "W8_rho")
    lam_c = (0.0, 0.2, 0.3, 0.35, 0.4, 0.5)          # lambda grid of the robustness checks
    # ---------------- g = 1 (a few minutes each), heaviest first
    for k in (0.0, 0.05, 0.25, 0.5):                 # (A) learning seeds and initial strategies
        for sl in (1, 2):
            p.add(rep, 1, k, seed_learn=sl)
        for ini in (0.0, 0.5):
            p.add(rep, 1, k, init=ini)
    p.add(rep, 1, 0.5, wdp="blind", seed_learn=1)
    p.add(rep, 1, 0.5, local_local=0, seed_learn=1)
    for al in (0.75, 1.5):                           # (C)
        for k in KAPPAS:
            p.add(adir, 1, k, alpha=al)
        p.add(adir, 1, 0.5, alpha=al, wdp="blind")
    for s in (0, 1):                                 # (D)
        for k in KAPPAS:
            p.add(rdir, 1, k, seed=s, rho=0.5)
    # ---------------- g = 2, 4 (seconds each)
    for g in (2, 4):
        for k in (0.0, 0.5):                         # (A)
            for sl in (1, 2):
                p.add(rep, g, k, lam=0.35, seed_learn=sl)
            for ini in (0.0, 0.5):
                p.add(rep, g, k, lam=0.35, init=ini)
        for k in KAPPAS:                             # (B)
            for lam in (0.25, 0.275, 0.3, 0.325, 0.375, 0.4, 0.425, 0.45, 0.475):
                p.add(lam_dir, g, k, lam=lam)
        for al in (0.75, 1.5):                       # (C)
            for k in KAPPAS:
                for lam in lam_c:
                    p.add(adir, g, k, alpha=al, lam=lam)
        for s in (0, 1):                             # (D)
            for k in KAPPAS:
                for lam in lam_c:
                    p.add(rdir, g, k, seed=s, rho=0.5, lam=lam)
    return p.jobs


def plan_step5():
    p = Plan()
    sel = os.path.join("eq_out", "W8_sel")
    long_run = dict(iters=300)
    # (A) g = 1, 300 iterations (~15 min each on PU1)
    for k in (0.0, 0.05, 0.25, 0.5):
        for ini in (0.0, 0.5, 1.0):
            p.add(sel, 1, k, init=ini, learn=long_run)
    # (B) chain economies (seconds each)
    for n in (2, 4, 8, 16, 32, 64, 128):
        d = os.path.join("eq_out", "CHAIN", f"n{n:03d}")
        for k in (0.0, 0.25, 0.5, 1.0, 2.0):
            p.add(d, 1, k, preset=f"CHAIN{n}")
        for k in (0.5, 1.0, 2.0):
            p.add(d, 1, k, preset=f"CHAIN{n}", wdp="blind")
    # (A) g = 2, 4 at lam = 0.35 (seconds each)
    for g in (2, 4):
        for k in (0.0, 0.5):
            for ini in (0.0, 0.5, 1.0):
                p.add(sel, g, k, lam=0.35, init=ini, learn=long_run)
    return p.jobs


def plan_step6():
    p = Plan()
    w12 = os.path.join("eq_out", "W12")
    heavy = dict(samples=1 << 16, iters=100)        # W12, g = 1: ~1.5-2 h per job
    light = dict(samples=1 << 16, iters=100)
    fine = dict(iters=300, nbins=2000)               # chain: finer bid grid, longer runs
    # ---------------- W12, g = 1 (heavy, first)
    for k in KAPPAS:
        p.add(w12, 1, k, preset="W12", learn=heavy)
    for k in (0.5, 1.0):
        p.add(w12, 1, k, preset="W12", learn=heavy, wdp="blind")
    p.add(w12, 1, 0.5, preset="W12", learn=heavy, local_local=0)
    # ---------------- chain economies with the finer grid (minutes each)
    for n in (128, 64, 32, 16, 8, 4, 2):
        d = os.path.join("eq_out", "CHAIN_fine", f"n{n:03d}")
        for k in (0.0, 0.25, 0.5, 1.0, 2.0):
            p.add(d, 1, k, preset=f"CHAIN{n}", learn=fine)
        for k in (0.5, 1.0, 2.0):
            p.add(d, 1, k, preset=f"CHAIN{n}", learn=fine, wdp="blind")
    # ---------------- W12, g = 2, 3, 4, 6, 12 (seconds to a few minutes each)
    for g in (2, 3, 4, 6, 12):
        for k in KAPPAS:
            for lam in (0.0, 0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5):
                p.add(w12, g, k, preset="W12", learn=light, lam=lam)
        for k in (0.5, 1.0):
            p.add(w12, g, k, preset="W12", learn=light, wdp="blind")
    return p.jobs


def plan_step7():
    p = Plan()
    fine = dict(iters=300, nbins=2000)
    for n in (128, 64, 32, 16, 8, 4, 2):
        d = os.path.join("eq_out", "CHAIN_fine", f"n{n:03d}")
        for k in (4.0, 8.0):                         # strong interference: 2*kappa*u0 >= 1
            p.add(d, 1, k, preset=f"CHAIN{n}", learn=fine)
            p.add(d, 1, k, preset=f"CHAIN{n}", learn=fine, wdp="blind")
        if n >= 32:                                  # global bidder strength alpha
            for k in (1.0, 8.0):
                for al in (0.5, 2.0):
                    p.add(d, 1, k, preset=f"CHAIN{n}", learn=fine, alpha=al)
    return p.jobs


def plan_step8():
    """All chain economies again, evaluated at the average of the last 100 of 300 iterates
    (the global bidder's best response oscillates in large chains)."""
    p = Plan()
    fine = dict(iters=300, nbins=2000)
    for n in (128, 64, 32, 16, 8, 4, 2):
        d = os.path.join("eq_out", "CHAIN_avg", f"n{n:03d}")
        for k in (0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
            p.add(d, 1, k, preset=f"CHAIN{n}", learn=fine, avg_last=100)
        for k in (0.5, 1.0, 2.0, 4.0, 8.0):
            p.add(d, 1, k, preset=f"CHAIN{n}", learn=fine, avg_last=100, wdp="blind")
        if n >= 32:
            for k in (1.0, 8.0):
                for al in (0.5, 2.0):
                    p.add(d, 1, k, preset=f"CHAIN{n}", learn=fine, avg_last=100, alpha=al)
    return p.jobs


PLANS = {"step3": plan_step3, "step4": plan_step4, "step5": plan_step5, "step6": plan_step6,
         "step7": plan_step7, "step8": plan_step8}


def paths(job):
    outdir, g, kappa, seed, v = job[:5]
    tag = job_tag(g, kappa, seed, SimpleNamespace(**v))
    return tag, os.path.join(outdir, tag + ".json"), os.path.join(outdir, tag + ".claim")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", required=True, choices=sorted(PLANS))
    ap.add_argument("--devices", default="cuda:0")
    ap.add_argument("--reclaim", action="store_true")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    os.chdir(HERE)
    jobs = PLANS[a.plan]()
    tags = [(j[0], paths(j)[0]) for j in jobs]
    if len(set(tags)) != len(tags):
        raise RuntimeError("plan error: two jobs share a tag")
    outdirs = sorted({j[0] for j in jobs})
    for d in outdirs:
        os.makedirs(os.path.join(d, "logs"), exist_ok=True)

    if a.list:
        n = {"done": 0, "claimed": 0, "todo": 0}
        for job in jobs:
            tag, done, claim = paths(job)
            state = "done" if os.path.exists(done) else ("claimed" if os.path.exists(claim) else "todo")
            n[state] += 1
            print(f"{state:>8}  {job[0]}/{tag}")
        print(f"\n{len(jobs)} jobs: {n}")
        return

    host = socket.gethostname()
    devices = [s.strip() for s in a.devices.split(",") if s.strip()]
    q = queue.Queue()
    for job in jobs:
        q.put(job)
    lock = threading.Lock()
    t_all = time.perf_counter()
    print(f"plan {a.plan}: {len(jobs)} jobs; {host} workers on {devices}", flush=True)

    def worker(dev):
        while True:
            try:
                job = q.get_nowait()
            except queue.Empty:
                return
            outdir, g, kappa, seed, v, preset, lr = job
            tag, done, claim = paths(job)
            if os.path.exists(done):
                continue
            try:
                fd = os.open(claim, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{host} {dev} {time.ctime()}\n".encode())
                os.close(fd)
            except FileExistsError:
                if not a.reclaim:
                    continue
            cmd = [sys.executable, GE, "run", "--preset", preset, "--g", str(g), "--kappa", repr(kappa),
                   "--seed", str(seed), "--device", dev, "--outdir", outdir]
            for k, val in list(v.items()) + list(lr.items()):
                cmd += [f"--{k}", repr(val) if isinstance(val, float) else str(val)]
            t0 = time.perf_counter()
            with open(os.path.join(outdir, "logs", tag + ".log"), "w") as lf:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT).returncode
            try:
                os.remove(claim)
            except OSError:
                pass
            with lock:
                print(f"[{'done' if rc == 0 else 'FAILED rc=%d' % rc}] {outdir}/{tag} on {host}:{dev} "
                      f"{(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    threads = [threading.Thread(target=worker, args=(d,)) for d in devices]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # wait for the jobs still running on the other machine
    while True:
        busy = [paths(j)[0] for j in jobs if os.path.exists(paths(j)[2]) and not os.path.exists(paths(j)[1])]
        if not busy:
            break
        print(f"waiting for {len(busy)} job(s) claimed elsewhere ...", flush=True)
        time.sleep(30)

    for d in outdirs:
        subprocess.run([sys.executable, GE, "table", "--outdir", d])
    missing = [f"{j[0]}/{paths(j)[0]}" for j in jobs if not os.path.exists(paths(j)[1])]
    print(f"\n{len(jobs) - len(missing)}/{len(jobs)} jobs done in total, "
          f"{(time.perf_counter() - t_all) / 60:.1f} min on {host}")
    if missing:
        print("MISSING (see their logs):\n  " + "\n  ".join(missing))
    print("POOL DONE")


if __name__ == "__main__":
    main()
