#!/usr/bin/env python3
"""
Figures for the paper, from the eq_out/*/table.json files written by ge_equilibrium.py.

  python analysis/make_figs.py --data results/eq_out --out derived/figs

Writes figs/*.pdf (+ .png previews) and figs/numbers.json (the numbers quoted in the text).
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# categorical slots, fixed order (validated: light surface, CVD-safe with markers + legend)
C = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]
GREY = "#6f6f6b"
INK = "#1f1f1d"
BLUE_RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]
MARK = ["o", "s", "^", "D", "v", "P", "X", "*"]

plt.rcParams.update({
    "font.family": "serif", "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9,
    "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": "#8a8a85", "axes.linewidth": 0.6, "xtick.color": "#4a4a46",
    "ytick.color": "#4a4a46", "axes.labelcolor": INK, "text.color": INK,
    "grid.color": "#e4e4e0", "grid.linewidth": 0.5, "lines.linewidth": 1.6,
    "lines.markersize": 4.5, "savefig.dpi": 200, "pdf.fonttype": 42,
})
EPS_CONV = 5e-3
EPS_CHAIN = 1e-2           # chain economies: epsilon-BNE tolerance used in Figure 2


def load(path):
    with open(path) as f:
        return json.load(f)


def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"), bbox_inches="tight")
    fig.savefig(os.path.join(out, name + ".png"), bbox_inches="tight", dpi=170)
    plt.close(fig)


def eps_of(r):
    return max(r.get("eps_local_abs", 0.0), r.get("eps_regional_abs", 0.0))


def converged(r, tol=None):
    return eps_of(r) <= (EPS_CONV if tol is None else tol)


# ------------------------------------------------------------------ granularity optima / wedge
def optima(rows_g1, rows_coarse, gs):
    """rows keyed by (kappa, lam, g) -> dict; g = 1 independent of lam."""
    W = {}
    for r in rows_coarse:
        W[(r["kappa"], r["lam"], r["g"])] = r
    out = {}
    for k in sorted({r["kappa"] for r in rows_g1}):
        g1 = [r for r in rows_g1 if r["kappa"] == k][0]
        lams = sorted({lam for (kk, lam, g) in W if kk == k})
        rows = []
        for lam in lams:
            cand = {1: g1}
            ok = True
            for g in gs[1:]:
                if (k, lam, g) not in W:
                    ok = False
                    break
                cand[g] = W[(k, lam, g)]
            if not ok:
                continue
            weq = {g: cand[g]["welfare_eq_per_cell"] for g in cand}
            wfb = {g: cand[g]["welfare_fb_per_cell"] for g in cand}
            rev = {g: cand[g]["revenue_eq_over_fb"] * cand[g]["welfare_fb_per_cell"] for g in cand}
            rows.append(dict(lam=lam, weq=weq, wfb=wfb, rev=rev,
                             g_eq=max(weq, key=weq.get), g_fb=max(wfb, key=wfb.get),
                             g_rev=max(rev, key=rev.get),
                             De=max(weq[g] for g in weq if g > 1) - weq[1],
                             Df=max(wfb[g] for g in wfb if g > 1) - wfb[1]))
        out[k] = rows
    return out


def crossing(rows, key):
    pts = [(r["lam"], r[key]) for r in rows]
    for (l0, d0), (l1, d1) in zip(pts, pts[1:]):
        if d0 < 0 <= d1:
            return l0 + (l1 - l0) * (-d0) / (d1 - d0), False
    if pts and pts[0][1] >= 0:
        return pts[0][0], False
    return (pts[-1][0] if pts else float("nan")), True        # not reached: lower bound


def wedges(opt):
    res = {}
    for k, rows in opt.items():
        le, _ = crossing(rows, "De")
        lf, lb = crossing(rows, "Df")
        res[k] = dict(lam_eq=le, lam_fb=lf, wedge=lf - le, lower_bound=lb)
    return res


def economies(data):
    """The six economies with a lambda grid: (label, rows_g1, rows_coarse, gs)."""
    out = []
    lam = load(os.path.join(data, "W8_lam", "table.json"))
    base = [r for r in lam if r.get("variant", "") in ("",) or
            r.get("variant", "") == (f"_lam{r['lam']:g}" if r["lam"] else "")]
    out.append(("W8", [r for r in base if r["g"] == 1], [r for r in base if r["g"] > 1], (1, 2, 4)))
    A = load(os.path.join(data, "W8_alpha", "table.json"))
    for al in (0.75, 1.5):
        sub = [r for r in A if r["alpha"] == al and r["wdp"] == "aware"]
        out.append((f"W8, $\\alpha={al:g}$", [r for r in sub if r["g"] == 1],
                    [r for r in sub if r["g"] > 1], (1, 2, 4)))
    R = load(os.path.join(data, "W8_rho", "table.json"))
    for s in (0, 1):
        sub = [r for r in R if r["seed"] == s]
        out.append((f"W8, $\\rho=0.5$ (map {s})", [r for r in sub if r["g"] == 1],
                    [r for r in sub if r["g"] > 1], (1, 2, 4)))
    W12 = load(os.path.join(data, "W12", "table.json"))
    sub = [r for r in W12 if r["wdp"] == "aware" and r["local_local"] == 1]
    out.append(("W12", [r for r in sub if r["g"] == 1], [r for r in sub if r["g"] > 1],
                (1, 2, 3, 4, 6, 12)))
    return out


# ------------------------------------------------------------------ figures
def fig_schematic(out):
    fig, ax = plt.subplots(figsize=(6.3, 2.35))
    Wd, N = 8, 24
    for x in range(N + 1):
        ax.plot([x, x], [0, Wd], color="#e4e4e0", lw=0.5, zorder=1)
    for y in range(Wd + 1):
        ax.plot([0, N], [y, y], color="#e4e4e0", lw=0.5, zorder=1)
    for x in range(0, N + 1, 2):                           # g = 2 license boundaries
        ax.plot([x, x], [0, Wd], color="#b9b9b3", lw=0.9, zorder=2)
    for y in range(0, Wd + 1, 2):
        ax.plot([0, N], [y, y], color="#b9b9b3", lw=0.9, zorder=2)
    # winning regional (columns 0-7) and winning locals (g = 2 licenses) further right
    ax.add_patch(Rectangle((0, 0), 8, Wd, facecolor=C[0], alpha=0.30, edgecolor=C[0], lw=1.6, zorder=3))
    loc = [(8, 0), (8, 4), (10, 2), (10, 6), (12, 6), (14, 0), (16, 4), (18, 6), (20, 2), (22, 0), (22, 6)]
    for (x, y) in loc:
        ax.add_patch(Rectangle((x + 0.06, y + 0.06), 1.88, 1.88, facecolor=C[1], alpha=0.75,
                               edgecolor="white", lw=0.8, zorder=4))
    # interference edges between different winners
    edges = []
    S = {(x + dx, y + dy) for (x, y) in loc for dx in (0, 1) for dy in (0, 1)}
    owner = {}
    for i, (x, y) in enumerate(loc):
        for dx in (0, 1):
            for dy in (0, 1):
                owner[(x + dx, y + dy)] = i
    for (cx, cy) in S:
        for (nx, ny) in ((cx + 1, cy), (cx, cy + 1), (cx - 1, cy)):
            if nx < 8 and nx >= 0 and cx == 8:                 # touching the regional
                edges.append(((8, cy), (8, cy + 1)))
            if (nx, ny) in S and owner[(nx, ny)] != owner[(cx, cy)]:
                if nx != cx:
                    xm = max(nx, cx)
                    edges.append(((xm, cy), (xm, cy + 1)))
                else:
                    ym = max(ny, cy)
                    edges.append(((cx, ym), (cx + 1, ym)))
    for (p, q) in set(edges):
        ax.plot([p[0], q[0]], [p[1], q[1]], color=C[7], lw=2.6, solid_capstyle="butt", zorder=5)
    # regional footprints (overlapping by half)
    for i, a in enumerate((0, 4, 8, 12, 16)):
        off = 0.12 * (i % 2)
        ax.add_patch(Rectangle((a + off, -0.55 - 0.32 * i), 8 - 2 * off, 0.22, facecolor=GREY,
                               alpha=0.55, edgecolor="none", zorder=3, clip_on=False))
    ax.text(4, Wd / 2, "winning\nregional\nbidder", ha="center", va="center", fontsize=8, color=INK, zorder=6)
    ax.text(16, Wd + 0.35, "winning local bidders (licenses $g\\times g$, here $g=2$)",
            ha="center", va="bottom", fontsize=8, color=INK)
    ax.text(N + 0.4, -1.15, "regional\nfootprints", ha="left", va="center", fontsize=7.5, color=GREY)
    ax.plot([N + 0.6, N + 1.4], [Wd - 1.0, Wd - 1.0], color=C[7], lw=2.6)
    ax.text(N + 1.6, Wd - 1.0, "interference\nedge ($-\\kappa u_0$\neach side)", ha="left",
            va="center", fontsize=7.5)
    ax.set_xlim(-0.2, N + 6.5)
    ax.set_ylim(-2.3, Wd + 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, out, "fig1_schematic")


def fig_chain(data, out, nums, local_game=None):
    ns = [2, 4, 8, 16, 32, 64, 128]
    rows = {}
    # last-iterate runs (CHAIN_fine) and averaged-iterate runs (CHAIN_avg): for every economy keep
    # the strategy profile with the smaller utility loss epsilon (each one is verified on its own)
    chain_dir = [d for d in ("CHAIN_fine", "CHAIN_avg") if os.path.isdir(os.path.join(data, d))]
    for d in chain_dir:
        for n in ns:
            p = os.path.join(data, d, f"n{n:03d}", "table.json")
            if not os.path.exists(p):
                continue
            for r in load(p):
                key = (n, r["kappa"], r["wdp"], r.get("alpha", 1.0))
                r["source"] = d
                if key not in rows or eps_of(r) < eps_of(rows[key]):
                    rows[key] = r
    lg = {}
    if local_game and os.path.exists(local_game):
        for r in load(local_game):
            lg[r["kappa"]] = r
    series = [("no interference ($\\kappa=0$)", 0.0, "aware", GREY, "o")]
    for j, k in enumerate((0.5, 1.0, 8.0)):
        series.append((f"aware, $\\kappa={k:g}$", k, "aware", C[j], MARK[(j + 1) % len(MARK)]))
    series.append(("blind, $\\kappa=1$", 1.0, "blind", C[6], "x"))
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.7))
    chain_nums = {}
    for (lab, k, wdp, col, mk) in series:
        xs, ys, ps, conv = [], [], [], []
        for n in ns:
            r = rows.get((n, k, wdp, 1.0))
            if r is None:
                continue
            xs.append(n)
            ys.append(r["bid_over_value_local"])
            ps.append(1.0 - r["regional_winners_eq"])
            conv.append(converged(r, EPS_CHAIN))
        if not xs:
            continue
        chain_nums[lab] = dict(n=xs, bv=ys, p_locals=ps, converged=conv)
        ls = "--" if wdp == "blind" else "-"
        for ax, yy in ((axs[0], ys), (axs[1], ps)):
            cx = [x for x, c in zip(xs, conv) if c]               # lines through converged points only
            cy = [y for y, c in zip(yy, conv) if c]
            ax.plot(cx, cy, ls=ls, color=col, lw=1.4, zorder=2)
            for x, y, c in zip(xs, yy, conv):
                ax.plot([x], [y], marker=mk, color=col, ms=4.5, zorder=3, alpha=(1.0 if c else 0.4),
                        mfc=(col if c else "white"), mew=1.0, ls="none")
            ax.plot([], [], ls=ls, marker=mk, color=col, label=lab)
        if wdp == "aware" and k in lg:                   # n -> infinity prediction (local game)
            axs[0].plot([150, 260], [lg[k]["bid_over_value_local"]] * 2, color=col, lw=2.2, zorder=2)
            axs[1].plot([150, 260], [lg[k]["m_star"]] * 2, color=col, lw=2.2, zorder=2)
    for ax in axs:
        ax.set_xscale("log", base=2)
        ax.set_xticks(ns + [200])
        ax.set_xticklabels([str(n) for n in ns] + ["$\\infty$"])
        ax.set_xlim(1.6, 300)
        ax.set_xlabel("number of local bidders $n$")
        ax.grid(True, axis="y")
    axs[0].set_ylabel("mean bid / mean value (locals)")
    axs[0].set_ylim(0, 0.8)
    axs[1].set_ylabel("P(locals' side wins)")
    axs[1].set_ylim(0, 0.6)
    axs[0].set_title("(a) local bids")
    axs[1].set_title("(b) locals win against the global bidder")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.12))
    save(fig, out, "fig2_chain")
    nums["chain"] = chain_nums
    nums["chain_dir"] = chain_dir
    nums["local_game"] = {str(k): dict(bv=r["bid_over_value_local"], m_star=r["m_star"],
                                       p=r["p_locals_pred"], eps=r["eps_abs"]) for k, r in lg.items()}
    alpha = {}
    for n in (32, 64, 128):
        for k in (1.0, 8.0):
            for al in (0.5, 1.0, 2.0):
                r = rows.get((n, k, "aware", al))
                if r is not None:
                    alpha[f"n{n}_k{k:g}_a{al:g}"] = dict(bv=r["bid_over_value_local"],
                                                        p=1.0 - r["regional_winners_eq"],
                                                        eff=r["efficiency"], eps=eps_of(r),
                                                        source=r["source"])
    nums["chain_alpha"] = alpha


def fig_mechanism(data, out, nums):
    lam = load(os.path.join(data, "W8_lam", "table.json"))
    mech = load(os.path.join(data, "W8_mech", "table.json"))
    aware = {r["kappa"]: r for r in lam if r["g"] == 1 and r.get("variant", "") == ""}
    for r in mech:
        if r["g"] == 1 and r.get("variant", "") == "":
            aware.setdefault(r["kappa"], r)
    # The baseline runs for some kappa were repeated with a cap of 300 instead of 100 learning
    # iterations (W8_sel, same seed and initial strategy). Keep the run with the smaller epsilon.
    sel_path = os.path.join(data, "W8_sel", "table.json")
    if os.path.exists(sel_path):
        for r in load(sel_path):
            if (r["g"] == 1 and r.get("variant", "") == "" and r["wdp"] == "aware"
                    and r["local_local"] == 1 and r["kappa"] in aware
                    and eps_of(r) < eps_of(aware[r["kappa"]])):
                aware[r["kappa"]] = r
    blind = {r["kappa"]: r for r in mech if r["g"] == 1 and r["wdp"] == "blind"}
    noll = {r["kappa"]: r for r in mech if r["g"] == 1 and r["local_local"] == 0}
    res = {r["reserve_kappa"]: r for r in mech if r["g"] == 1 and r.get("reserve_kappa", 0) > 0}
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6))
    specs = [("interference-aware WDP", aware, C[0], "o", "-"),
             ("interference-blind WDP", blind, C[6], "x", "--"),
             ("aware, no local-local interference", noll, C[2], "^", ":"),
             ("$\\kappa=0$ with reserve level $R$ (x-axis: $R$)", res, C[1], "s", "-.")]
    mech_nums = {}
    for (lab, d, col, mk, ls) in specs:
        ks = sorted(d)
        if not ks:
            continue
        mech_nums[lab] = {str(k): dict(eff=d[k]["efficiency"], bv=d[k]["bid_over_value_local"],
                                       weq=d[k]["welfare_eq_per_cell"]) for k in ks}
        axs[0].plot(ks, [d[k]["bid_over_value_local"] for k in ks], ls=ls, marker=mk, color=col, label=lab)
        axs[1].plot(ks, [d[k]["efficiency"] for k in ks], ls=ls, marker=mk, color=col)
    for ax in axs:
        ax.set_xlabel("interference strength $\\kappa$")
        ax.grid(True, axis="y")
    axs[0].set_ylabel("mean bid / mean value (locals)")
    axs[1].set_ylabel("efficiency $W_{\\mathrm{eq}}/W_{\\mathrm{fb}}$")
    fig.subplots_adjust(wspace=0.38)
    axs[0].set_title("(a) local bids, W8, $g=1$")
    axs[1].set_title("(b) efficiency, W8, $g=1$")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.2))
    save(fig, out, "fig3_mechanism")
    nums["mechanism_W8"] = mech_nums


def fig_w12_welfare(data, out, nums):
    T = load(os.path.join(data, "W12", "table.json"))
    sub = [r for r in T if r["wdp"] == "aware" and r["local_local"] == 1]
    gs = (1, 2, 3, 4, 6, 12)
    opt = optima([r for r in sub if r["g"] == 1], [r for r in sub if r["g"] > 1], gs)
    lams = (0.0, 0.2, 0.3, 0.4, 0.5)
    fig, axs = plt.subplots(1, 2, figsize=(6.6, 2.6), sharey=True)
    for ax, k in zip(axs, (0.0, 0.5)):
        rows = {round(r["lam"], 3): r for r in opt[k]}
        for j, lam in enumerate(lams):
            r = rows[round(lam, 3)]
            col = BLUE_RAMP[j]
            ax.plot(range(len(gs)), [r["weq"][g] for g in gs], color=col, marker="o", ms=3.5,
                    label=f"$\\lambda={lam:g}$")
            ax.plot(range(len(gs)), [r["wfb"][g] for g in gs], color=col, ls=":", lw=1.1)
            ge = r["g_eq"]
            ax.plot([gs.index(ge)], [r["weq"][ge]], marker="o", ms=7, mfc="none", mec=INK, mew=1.0)
        ax.set_xticks(range(len(gs)))
        ax.set_xticklabels([str(g) for g in gs])
        ax.set_xlabel("license size $g$ (license $= g\\times g$ cells)")
        ax.set_title(f"({'a' if k == 0 else 'b'}) W12, $\\kappa={k:g}$")
        ax.grid(True, axis="y")
    axs[0].set_ylabel("welfare per cell")
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.17))
    save(fig, out, "fig4_w12_welfare")
    nums["W12_optima"] = {str(k): [dict(lam=r["lam"], g_eq=r["g_eq"], g_fb=r["g_fb"], g_rev=r["g_rev"])
                                   for r in rows] for k, rows in opt.items()}
    return opt


def fig_optimal_map(opt, out):
    kap = sorted(opt)
    lams = [r["lam"] for r in opt[kap[0]]]
    gs = [1, 2, 3, 4, 6, 12]
    cmap = matplotlib.colors.ListedColormap(["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#104281"])
    fig, axs = plt.subplots(1, 3, figsize=(6.8, 2.2), sharey=True)
    for ax, key, title in zip(axs, ("g_eq", "g_fb", "g_rev"),
                              ("(a) Auction welfare", "(b) First-best welfare", "(c) Revenue")):
        M = np.array([[gs.index(next(r for r in opt[k] if r["lam"] == lam)[key]) for lam in lams]
                      for k in kap])
        ax.imshow(M, cmap=cmap, vmin=-0.5, vmax=5.5, aspect="auto", origin="lower")
        for i in range(len(kap)):
            for j in range(len(lams)):
                ax.text(j, i, str(gs[M[i, j]]), ha="center", va="center", fontsize=7,
                        color=("white" if M[i, j] >= 3 else INK))
        ax.set_xticks(range(len(lams)))
        ax.set_xticklabels([f"{lam:g}" for lam in lams], rotation=90)
        ax.set_xlabel("local scalability $\\lambda$")
        ax.set_title(title)
        for s in ax.spines.values():
            s.set_visible(False)
    axs[0].set_yticks(range(len(kap)))
    axs[0].set_yticklabels([f"{k:g}" for k in kap])
    axs[0].set_ylabel("$\\kappa$")
    save(fig, out, "fig5_optimal_g_map")


def fig_wedge(data, out, nums):
    ecos = economies(data)
    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    wn = {}
    for j, (lab, g1, coarse, gs) in enumerate(ecos):
        w = wedges(optima(g1, coarse, gs))
        ks = sorted(w)
        wn[lab] = {str(k): w[k] for k in ks}
        col = C[j]
        mk = MARK[j]
        ax.plot(ks, [w[k]["wedge"] for k in ks], color=col, marker=mk, label=lab, lw=1.3)
        for k in ks:
            if w[k]["lower_bound"]:
                ax.annotate("", xy=(k, w[k]["wedge"] + 0.035), xytext=(k, w[k]["wedge"]),
                            arrowprops=dict(arrowstyle="->", color=col, lw=0.9))
    ax.set_xlabel("interference strength $\\kappa$")
    ax.set_ylabel("wedge $\\lambda_{\\mathrm{fb}}-\\lambda_{\\mathrm{eq}}$")
    ax.grid(True, axis="y")
    top = max(w["wedge"] for lab in wn for w in wn[lab].values())
    ax.set_ylim(0, top + 0.06)
    ax.legend(frameon=False, fontsize=7, loc="upper right")
    save(fig, out, "fig6_wedge")
    nums["wedges"] = wn


def w12_tables(data, nums):
    T = load(os.path.join(data, "W12", "table.json"))
    g1 = {(r["kappa"], r.get("variant", "")): r for r in T if r["g"] == 1}
    nums["W12_g1"] = {f"{k}{v}": dict(eff=r["efficiency"], eff_mt=r.get("efficiency_mech_truth"),
                                       bv=r["bid_over_value_local"], weq=r["welfare_eq_per_cell"],
                                       wfb=r["welfare_fb_per_cell"], regA_eq=r["regional_area_eq"],
                                       regA_fb=r["regional_area_fb"], eps_l=r["eps_local_abs"],
                                       eps_r=r["eps_regional_abs"])
                      for (k, v), r in sorted(g1.items())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="figs")
    ap.add_argument("--local_game", default=None, help="local_game.json from local_game.py")
    ap.add_argument("--extras", action="store_true", help="Include supplementary diagnostics")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    nums = {}
    fig_schematic(a.out)
    if a.extras: fig_chain(a.data, a.out, nums, a.local_game)
    if a.extras: fig_mechanism(a.data, a.out, nums)
    opt = fig_w12_welfare(a.data, a.out, nums)
    fig_optimal_map(opt, a.out)
    if a.extras: fig_wedge(a.data, a.out, nums)
    w12_tables(a.data, nums)
    with open(os.path.join(a.out, "numbers.json"), "w") as f:
        json.dump(nums, f, indent=1)
    print("figures:", sorted(os.path.basename(p) for p in glob.glob(os.path.join(a.out, "*.pdf"))))


if __name__ == "__main__":
    main()
