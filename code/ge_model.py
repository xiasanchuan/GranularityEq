#!/usr/bin/env python3
"""
Strip economy across licence granularity  ->  pairwise max-plus model.

Economy (independent of the granularity g; generated once per seed)
  Finest grid: W rows x N columns of cells (a strip; the solver sweeps along the columns).
  Local bidders   : one per occupied cell (each cell is occupied with probability rho), value
                    v ~ U[0, 1], single-minded: needs the licence that contains its home cell.
  Regional bidders: want all W rows of the columns [a, a + ell), a = 0, stride, 2*stride, ...
                    (stride < ell: neighbouring regions overlap), value ~ U[0, alpha * n_a] with
                    n_a = number of locals inside the region (alpha = 1: same mean as the sum of
                    the local values inside the region).
  Bidder ids: locals 0..m-1 sorted by (column, row), then regionals m..m+R-1.  Ids, positions and
  value draws do not depend on g, so the SAME economy is compared across granularities.

Granularity g (must divide W, N, ell and stride): licences are the g x g blocks of cells.
  A winning local holds its whole g x g licence; a winning regional holds its region.
  Hard constraints: the cell sets of two winners are disjoint.
  Interference ("flat" form of the WDP-X paper): for every 4-neighbour pair of cells held by two
  DIFFERENT winners, each of the two winners loses kappa * u0.  The loss does not depend on types
  => private values with a type-independent allocative externality => VCG is truthful.
  Welfare = sum of winners' values - 2 * kappa * u0 * (# cell edges between different winners).
  u0 = 0.125 = E[v_local] / 4: an average local enclosed on all four sides at g = 1 loses the
  fraction kappa of its value.

Model (what the solver sees)
  One BINARY variable per licence that contains >= 1 local (state 1 = "held by a local"; its
  weight is the highest local bid inside: with the flat form nobody else cares WHICH local holds
  it) and one binary variable per regional bidder.  Pairwise terms between variables:
      hard[1, 1] = True   if the two cell sets intersect,
      nsh[1, 1]  = number of cell edges between the two (disjoint) cell sets.
  The tables are stored as (K_u, K_v) arrays so that the solver stays generic in K.

Variants (mechanism tests)
  local_local=False : no interference between two LOCAL winners (local-regional and
                      regional-regional interference are kept).  This changes the economy itself.
  M.boundary[v]     : number of cell edges between the cells of variable v and the other cells of
                      the map (4 for an interior licence at g = 1); used for the reserve price
                      r_v = 2 * reserve_kappa * u0 * boundary[v] in ge_equilibrium.py.

Requires: numpy scipy.
"""
import numpy as np
import scipy.sparse as sp

U0_DEFAULT = 0.125


class Model:
    """Plain container, filled by build_model()."""


def make_economy(W, N, rho=1.0, ell=8, stride=4, alpha=1.0, seed=0):
    """Positions of the bidders on the finest grid (no granularity yet)."""
    if W < 1 or N < 1:
        raise ValueError("W and N must be >= 1")
    rng = np.random.default_rng(seed)
    occ = np.ones((W, N), bool) if rho >= 1.0 else (rng.random((W, N)) < rho)
    if not occ.any():
        occ[0, 0] = True
    cols, rows = np.nonzero(occ.T)                      # sorted by column, then row
    m = len(rows)
    if ell > 0:
        if stride < 1:
            raise ValueError("stride must be >= 1")
        starts = np.arange(0, N - ell + 1, stride, dtype=np.int64)
    else:
        starts = np.zeros(0, np.int64)
    n_in = np.array([int(occ[:, a:a + ell].sum()) for a in starts], dtype=np.float64)
    vmax = np.concatenate([np.ones(m), alpha * np.maximum(n_in, 1.0)])
    return dict(W=int(W), N=int(N), rho=float(rho), ell=int(ell), stride=int(stride),
                alpha=float(alpha), seed=int(seed),
                loc_row=rows.astype(np.int64), loc_col=cols.astype(np.int64),
                reg_start=starts, n_local=int(m), n_regional=int(len(starts)),
                n_bidders=int(m + len(starts)), vmax=vmax)


def build_model(econ, g, kappa, u0=U0_DEFAULT, local_local=True):
    """Pairwise model of the economy at granularity g and interference strength kappa.
    local_local=False switches off the interference between two local winners."""
    W, N, ell, stride = econ["W"], econ["N"], econ["ell"], econ["stride"]
    m, R = econ["n_local"], econ["n_regional"]
    lr, lc, starts = econ["loc_row"], econ["loc_col"], econ["reg_start"]
    g = int(g)
    if g < 1 or W % g or N % g:
        raise ValueError(f"g={g} must divide W={W} and N={N}")
    if R and (ell % g or stride % g):
        raise ValueError(f"g={g} must divide ell={ell} and stride={stride} "
                         f"(regions must be unions of licences)")
    if kappa < 0:
        raise ValueError("kappa must be >= 0 (negative externalities only)")

    # ---- licence variables (only licences that contain at least one local) -------------------
    Hg = W // g
    lic = (lc // g) * Hg + (lr // g)                    # column-major licence id of each local
    lic_ids, inv = np.unique(lic, return_inverse=True)
    inv = np.asarray(inv).ravel().astype(np.int64)      # local -> licence variable
    n_lv = len(lic_ids)
    n_var = n_lv + R
    cnt = np.bincount(inv, minlength=n_lv)
    order_loc = np.lexsort((np.arange(m), inv))         # locals sorted by (variable, id)
    first = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    slot = np.arange(m) - first[inv[order_loc]]
    Kmax = max(2, int(cnt.max()))
    members = np.full((n_lv, Kmax), m + R, dtype=np.int64)   # padded with a dummy bidder id
    members[inv[order_loc], slot] = order_loc

    K = np.full(n_var, 2, dtype=np.int64)
    var_opt0 = np.arange(n_var, dtype=np.int64)         # one option (state 1) per variable

    # ---- cell sets of the variables (cell index = column * W + row) --------------------------
    dr, dc = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
    dr, dc = dr.ravel(), dc.ravel()
    cl, rl = lic_ids // Hg, lic_ids % Hg
    cell_lic = (cl[:, None] * g + dc[None, :]) * W + (rl[:, None] * g + dr[None, :])
    rows = [np.repeat(np.arange(n_lv), g * g)]
    cols = [cell_lic.ravel()]
    for k, a in enumerate(starts):
        cells = np.arange(int(a) * W, (int(a) + ell) * W, dtype=np.int64)
        rows.append(np.full(len(cells), n_lv + k, dtype=np.int64))
        cols.append(cells)
    rows, cols = np.concatenate(rows), np.concatenate(cols)
    A = sp.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n_var, W * N))
    var_cells = np.asarray(A.sum(axis=1)).ravel().astype(np.int64)

    j = np.arange(W * N, dtype=np.int64)
    dn = (j % W) < W - 1
    rt = j + W < W * N
    src = np.concatenate([j[dn], j[rt]])
    dst = np.concatenate([j[dn] + 1, j[rt] + W])
    Gm = sp.coo_matrix((np.ones(len(src)), (src, dst)), shape=(W * N, W * N))
    Gm = (Gm + Gm.T).tocsr()
    Ov = (A @ A.T).tocoo()                              # shared cells      -> hard conflict
    AGA = (A @ Gm @ A.T).tocsr()                        # cell edges between -> interference
    deg = np.asarray(Gm.sum(axis=1)).ravel()            # neighbours of every cell
    boundary = np.asarray(A @ deg).ravel() - AGA.diagonal()   # edges leaving the variable's cells
    Ad = AGA.tocoo()

    # ---- sweep order: by leftmost column; a regional enters before the licences of its column
    keys = [(int(cl[k]) * g, 1, int(rl[k]), k) for k in range(n_lv)]
    keys += [(int(a), 0, k, n_lv + k) for k, a in enumerate(starts)]
    order = [t[3] for t in sorted(keys)]
    pos = np.empty(n_var, np.int64)
    pos[order] = np.arange(n_var)

    # ---- pair tables, key (u, v) with u earlier than v in the sweep order --------------------
    pairs = {}

    def table(a, b):
        u, v = (a, b) if pos[a] < pos[b] else (b, a)
        key = (int(u), int(v))
        if key not in pairs:
            pairs[key] = [np.zeros((2, 2), bool), np.zeros((2, 2), np.int64)]
        return pairs[key]

    for a, b in zip(Ov.row, Ov.col):
        if a < b:
            table(a, b)[0][1, 1] = True
    for a, b, n in zip(Ad.row, Ad.col, Ad.data):
        if a < b:
            if not local_local and a < n_lv and b < n_lv:
                continue                                # two licence (local) variables
            T = table(a, b)
            if not T[0][1, 1]:
                T[1][1, 1] = int(round(float(n)))

    M = Model()
    M.W, M.N, M.g, M.kappa, M.u0 = W, N, g, float(kappa), float(u0)
    M.n_local, M.n_regional, M.n_bidders = m, R, m + R
    M.n_lv, M.n_var = int(n_lv), int(n_var)
    M.K, M.var_opt0 = K, var_opt0
    M.order = order
    M.pairs = {k: (v[0], v[1]) for k, v in pairs.items()}
    M.loc_var = inv                                      # local bidder -> licence variable
    M.members = members                                  # (n_lv, Kmax) bidder ids, padded with m+R
    M.var_cells = var_cells
    M.boundary = boundary.astype(np.float64)            # (n_var,) boundary cell edges
    M.local_local = bool(local_local)
    M.meta = dict(W=W, N=N, g=g, kappa=float(kappa), u0=float(u0), n_local=m, n_regional=R,
                  local_local=bool(local_local),
                  n_licences=int((W // g) * (N // g)), n_var=int(n_var), n_pairs=len(pairs),
                  max_locals_per_licence=int(cnt.max()), ell=ell, stride=stride,
                  rho=econ["rho"], alpha=econ["alpha"], seed=econ["seed"])
    return M
