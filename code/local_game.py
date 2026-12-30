#!/usr/bin/env python3
"""
The n -> infinity limit of the chain economy (CHAIN<n>) under the interference-aware WDP:
the "local game" of the paper's decoupling theorem.  CPU only (numpy), a few seconds per kappa.

Chain: locals 1..n on a path, values v ~ U[0, 1]; one global bidder wants all n cells.
Interference: two adjacent winning locals each lose c = kappa * u0 (u0 = 0.125); the WDP
subtracts 2c per adjacent winning pair.  With the dynamic programme
    F_k(0) = max(F_{k-1}(0), F_{k-1}(1)),   F_k(1) = b_k + max(F_{k-1}(0), F_{k-1}(1) - 2c),
the difference delta_k = F_k(1) - F_k(0) obeys the one-dimensional recursion
    delta_k = b_k - clip(delta_{k-1}, 0, 2c),
and, given the bids of the others, local i is part of the best set of locals iff
    b_i > T_i = clip(deltaL_{i-1}, 0, 2c) + clip(deltaR_{i+1}, 0, 2c)
(deltaL from the left end, deltaR from the right end); if it wins it bears
    e_i = c * (1{deltaL_{i-1} > 2c} + 1{deltaR_{i+1} > 2c}).
Neither depends on b_i.  In the limit a local's expected utility from bid b is
    p * [ (v - b) K(b) - J(b) ],   K(b) = P(T < b),   J(b) = E[e ; T < b],
with p = P(locals' side beats the global bidder), which does not affect the best response.
This script computes the symmetric equilibrium beta* of that local game by damped best-response
iteration (same rules as ge_equilibrium.py), plus
    m*  = lim M_n / n  (value of the locals' side per cell at the equilibrium bids), and
    p   = min(1, m* / alpha)  (predicted probability that the locals win when the global value is
          U[0, alpha * n]: the global bidder bids just above M_n ~ n m* whenever its value exceeds it).
Compare with eq_out/CHAIN_fine/n128: bid_over_value_local and 1 - regional_winners_eq.

  python local_game.py                      # kappa = 0.25, 0.5, 1, 2, 4, 8
  python local_game.py --kappas 1,8 --chains 40000
"""
import argparse
import json

import numpy as np

U0 = 0.125


def simulate(vgrid, beta, c, R, L, burn, rng):
    """R independent chains of length L; samples of (T, e) at the sites burn..L-burn-1 and the
    per-cell growth of the locals' optimal value in the bulk."""
    v = rng.random((R, L))
    b = np.interp(v, vgrid, beta)
    twoc = 2.0 * c

    def sweep(bb):
        d = np.empty_like(bb)
        prev = np.full(bb.shape[0], -np.inf)
        F0 = np.zeros(bb.shape[0])
        F1 = np.full(bb.shape[0], -np.inf)
        M = np.empty_like(bb)
        for k in range(bb.shape[1]):
            cur = bb[:, k] - np.clip(prev, 0.0, twoc)
            d[:, k] = cur
            prev = cur
            F0, F1 = np.maximum(F0, F1), bb[:, k] + np.maximum(F0, F1 - twoc)
            M[:, k] = np.maximum(F0, F1)
        return d, M

    dL, ML = sweep(b)
    dR_rev, _ = sweep(b[:, ::-1])
    dR = dR_rev[:, ::-1]
    lo, hi = burn, L - burn                          # sites lo .. hi-1
    left = dL[:, lo - 1:hi - 1]
    right = dR[:, lo + 1:hi + 1]
    T = np.clip(left, 0.0, twoc) + np.clip(right, 0.0, twoc)
    e = c * ((left > twoc).astype(float) + (right > twoc).astype(float))
    m = float(((ML[:, hi - 1] - ML[:, lo - 1]) / (hi - lo)).mean())
    return T.ravel(), e.ravel(), m


def kj(T, e, bgrid):
    order = np.argsort(T, kind="stable")
    Ts, es = T[order], e[order]
    cut = np.searchsorted(Ts, bgrid, side="left")    # number of samples with T < b
    ce = np.concatenate([[0.0], np.cumsum(es)])
    N = float(len(T))
    return cut / N, ce[cut] / N


def best_response(vgrid, bgrid, K, J):
    U = (vgrid[:, None] - bgrid[None, :]) * K[None, :] - J[None, :]
    U = np.where(bgrid[None, :] > vgrid[:, None] * (1 + 1e-12) + 1e-12, -np.inf, U)
    k = np.argmax(U + 1e-12 * bgrid[None, :], axis=1)
    br = np.maximum.accumulate(bgrid[k])
    return br, U[np.arange(len(vgrid)), k]


def utility(vgrid, beta, bgrid, K, J):
    Ki = np.interp(beta, bgrid, K)
    Ji = np.interp(beta, bgrid, J)
    return (vgrid - beta) * Ki - Ji


def solve(kappa, a, rng, log=print):
    c = kappa * U0
    vgrid = np.linspace(0.0, 1.0, a.nv)
    bgrid = np.linspace(0.0, 1.0, a.nbins + 1)
    w = np.ones(a.nv)
    w[0] = w[-1] = 0.5
    w /= w.sum()
    beta = a.init * vgrid.copy()
    hist = []
    for it in range(a.iters):
        T, e, m = simulate(vgrid, beta, c, a.chains, a.length, a.burn, rng)
        K, J = kj(T, e, bgrid)
        br, ubr = best_response(vgrid, bgrid, K, J)
        ucur = utility(vgrid, beta, bgrid, K, J)
        eps = float((w * (ubr - ucur)).sum())        # in units of the mean value 1/2: x 2
        eta = max(a.eta_min, a.eta0 / (1.0 + it / a.eta_tau))
        d = float(np.abs(br - beta).mean())
        beta = (1.0 - eta) * beta + eta * br
        hist.append(dict(it=it, eta=eta, d_beta=d, eps=eps, m=m))
        if it % 10 == 0 or it == a.iters - 1:
            log(f"  kappa={kappa:<5g} it={it:>3} eta={eta:.3f} d_beta={d:.5f} eps={2 * eps:.2e} m*={m:.4f}")
    # final evaluation with fresh, larger samples
    T, e, m = simulate(vgrid, beta, c, 4 * a.chains, a.length, a.burn, rng)
    K, J = kj(T, e, bgrid)
    br, ubr = best_response(vgrid, bgrid, K, J)
    ucur = utility(vgrid, beta, bgrid, K, J)
    eps = 2.0 * float((w * (ubr - ucur)).sum())
    bov = float((w * beta).sum() / 0.5)               # mean bid / mean value, as in ge_equilibrium
    Kb = np.interp(beta, bgrid, K)
    return dict(kappa=kappa, c=c, bid_over_value_local=bov, m_star=m, eps_abs=eps,
                p_win_given_side=float((w * Kb).sum()),
                p_locals_pred={str(al): min(1.0, m / al) for al in a.alphas},
                vgrid=vgrid.tolist(), beta=beta.tolist(), history=hist)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kappas", default="0.25,0.5,1,2,4,8")
    ap.add_argument("--alphas", default="0.5,1,2")
    ap.add_argument("--chains", type=int, default=20000, help="independent chains per iteration")
    ap.add_argument("--length", type=int, default=121, help="sites per chain")
    ap.add_argument("--burn", type=int, default=40, help="sites ignored at each end")
    ap.add_argument("--iters", type=int, default=150)
    ap.add_argument("--nv", type=int, default=101)
    ap.add_argument("--nbins", type=int, default=2000)
    ap.add_argument("--eta0", type=float, default=0.5)
    ap.add_argument("--eta_min", type=float, default=0.03)
    ap.add_argument("--eta_tau", type=float, default=8.0)
    ap.add_argument("--init", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="local_game.json")
    a = ap.parse_args()
    a.alphas = [float(s) for s in a.alphas.split(",")]
    rng = np.random.default_rng(a.seed)
    res = []
    for kappa in [float(s) for s in a.kappas.split(",")]:
        print(f"kappa = {kappa:g}  (2c = {2 * kappa * U0:g})", flush=True)
        res.append(solve(kappa, a, rng, log=lambda s: print(s, flush=True)))
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"\n{'kappa':>6} {'2c':>5} {'b/v loc':>8} {'m*':>7} {'P(win|side)':>11} "
          + " ".join(f"{'p(a=' + format(al, 'g') + ')':>9}" for al in a.alphas) + f" {'eps':>9}")
    for r in res:
        print(f"{r['kappa']:>6g} {2 * r['c']:>5g} {r['bid_over_value_local']:>8.4f} {r['m_star']:>7.4f} "
              f"{r['p_win_given_side']:>11.4f} "
              + " ".join(f"{r['p_locals_pred'][str(al)]:>9.4f}" for al in a.alphas)
              + f" {r['eps_abs']:>9.2e}")
    print(f"\nwrote {a.out}.  p(a) = predicted probability that the locals' side wins against a "
          "global bidder with value U[0, a n].")


if __name__ == "__main__":
    main()
