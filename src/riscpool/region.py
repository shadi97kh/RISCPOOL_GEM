"""
Response bounds over a jointly calibrated source region.

The rectangular bounds of `identification` use a Bonferroni rectangle:
|e_j| <= Phi^{-1}(1-alpha/2n) for every j, where e_j = (logit q_j - Z_j)/sigma_j.
This is the sign convention of the code, q_j = expit(Z_j + sigma_j e_j); the
paper defines e_j with the opposite sign, so the paper's e_i = +zT is
e_i = -zT here. Under the Gaussian observation model e ~ N(0, I_n), and a
union bound over the n coordinates is loose in three separate ways:

  1. Union bound.  Calibrating the box jointly (Sidak) instead of by Bonferroni
     costs nothing, and gains almost nothing (about 0.2% at n=30).

  2. Budget allocation.  Only the requested targets' own coordinates enter the
     response directly; the other n-k coordinates enter only through the pooled
     sum, so equal error budget on all n need not be the best allocation.
     That tightening the k target slabs and loosening the rest narrows the
     interval is an observation, not a theorem: it holds on the matched panel
     at the default shape, and some shapes are wider than the Bonferroni
     rectangle (bounds/region/shape_sweep.py).

  3. Region shape.  The pooled sum sum_j g_j(q_j) is bounded over a box by
     z_box * sum_j |b_j| and over an l2 ball by R * ||b||_2. Neither dominates:
     the box wins when the gradient is concentrated (sparse interventions), the
     ball wins when it is spread (broad interventions, large n). At fixed
     constants their intersection is contained in each, so it is never worse
     than either. That containment fails after recalibration: scaling all
     three constants together to restore the joint level makes the
     intersection's competitor slab zO larger than the standalone box's, so
     the calibrated region can be looser than the Bonferroni rectangle in the
     competitor block. The shape sweep shows shapes wider than the rectangle,
     and bounds/region_analysis/exp_shape.py measures support ratios of 1.31,
     1.23 and 1.38 against the Bonferroni rectangle in the three n = 3 panel
     cells, where the ball never binds.

Region family (three parameters, jointly calibrated to level 1 - alpha up to
Monte Carlo error):

    Q(zT, zO, R) = {|e_i| <= zT, i in I}            target slabs
                 cap {|e_j| <= zO, j not in I}      competitor slabs
                 cap {||e||_2 <= R}                 pooled-deviation ball

Validity.  For the marginal bound on target i we optimize over the SUPERSET
    {|e_i| <= zT} x ({|e_j| <= zO} cap {||e_{-i}||_2 <= R}),
which decouples the target coordinate from the shared budget. On a product
region the monotonicity behind the sharp rectangular bounds applies unchanged:
dq'_i/dq_i > 0, so the minimizer pins e_i = -zT and the maximizer pins
e_i = +zT. No scan or grid over the target coordinate is needed, and the only
addition to the rectangular computation is the inner envelope. Like the rectangle,
the superset must satisfy whole-region positivity, a_L + sum_j x_j q_lower_j +
delta_L > 0; response_bounds_region checks it and raises InfeasibleRegion.

Inner envelope.  At fixed r the pooled term is separable but the ball couples
the coordinates, so we use the Lagrangian dual of the separable problem. Each
coordinate's contribution h_j is first replaced by a valid CELLWISE envelope on
|e| <= zO (a subgrid maximum padded by the cell's Lipschitz bound), computed
once per r. Then for every mu >= 0

    max_{||e||<=E, |e_j|<=zO} sum_j h_j(e_j)
      <= phi(mu) = mu E^2 + sum_j max_m ( Hb[j,m] - mu Esq[j,m] ),

which is convex in mu and finite at mu = 0, where it reduces to the envelope
of the rectangle with the target coordinate pinned and competitor slabs
[-zO, zO]. So the dual is never worse than that rectangle; this is not a
comparison with the Bonferroni rectangle, whose slabs are narrower than zO.
Every approximation errs outward: an overestimated H_max gives a smaller lower
root, hence a wider reported interval.
"""
from __future__ import annotations

import math
import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm, chi2

from . import identification as I


# ---------------------------------------------------------------------------
# cellwise envelope and separable dual
# ---------------------------------------------------------------------------
def _cell_envelope(Z, sig, x, xp, r, zb, want_max, ncell=20, nsub=6):
    """
    Valid cellwise envelope of h_j(e) = g_j(q_j(e); r) - g_j(q_j(0); r) on
    |e| <= zb, computed ONCE per r.

    Returns (Hb, Esq) of shape (n, ncell):
      Hb[j,m]   >= max (or <= min) of h_j over cell m
      Esq[j,m]  =  min of e^2 over cell m
    so that for any mu >= 0 and any e in cell m,
        h_j(e) - mu e^2  <=  Hb[j,m] - mu Esq[j,m].
    The subgrid maximum is padded by L * (spacing/2), where L is an analytic
    bound on |h'| over the cell, so the envelope is a guaranteed upper bound.
    On a cell t = expit(Z + sigma e) runs over [t_lo, t_hi] and
    |h'| = sigma t(1-t) |G1| with G1 = x' r / d^2 - x, d = 1 + (r-1) t.
    For fixed r, x' r / d^2 is monotone in t, so max |G1| is at a cell
    endpoint; max t(1-t) on [t_lo, t_hi] is 1/4 if the interval contains 1/2
    and otherwise its value at the endpoint nearer 1/2.
    """
    n = len(Z)
    edges = np.linspace(-zb, zb, ncell + 1)
    lo_e, hi_e = edges[:-1], edges[1:]
    # subgrid points inside every cell: (ncell, nsub)
    frac = np.linspace(0.0, 1.0, nsub)[None, :]
    pts = lo_e[:, None] + (hi_e - lo_e)[:, None] * frac          # (ncell,nsub)
    t = expit(Z[:, None] + sig[:, None] * pts.reshape(-1)[None, :])   # (n,P)
    h = xp[:, None] * (r * t / (1.0 - t + r * t)) - x[:, None] * t
    h0 = (xp * (r * expit(Z) / (1.0 - expit(Z) + r * expit(Z))) - x * expit(Z))
    h = h - h0[:, None]

    P = h.reshape(n, ncell, nsub)
    # Analytic bound on |dh/de| over each cell (not a sampled maximum).
    t_lo = expit(Z[:, None] + sig[:, None] * lo_e[None, :])         # (n,ncell)
    t_hi = expit(Z[:, None] + sig[:, None] * hi_e[None, :])
    tt = np.where((t_lo <= 0.5) & (t_hi >= 0.5), 0.25,
                  np.maximum(t_lo * (1.0 - t_lo), t_hi * (1.0 - t_hi)))
    G_lo = xp[:, None] * r / (1.0 + (r - 1.0) * t_lo)**2 - x[:, None]
    G_hi = xp[:, None] * r / (1.0 + (r - 1.0) * t_hi)**2 - x[:, None]
    L = sig[:, None] * tt * np.maximum(np.abs(G_lo), np.abs(G_hi))
    step = (hi_e - lo_e)[0] / (nsub - 1)
    pad = L * (step / 2.0)
    Hb = (P.max(axis=2) + pad) if want_max else (P.min(axis=2) - pad)

    esq = np.where((lo_e <= 0) & (hi_e >= 0), 0.0,
                   np.minimum(lo_e**2, hi_e**2))
    return Hb, np.broadcast_to(esq, (n, ncell))


def _dual_from_cells(Hb, Esq, base, E, iters=45):
    """
    Upper bound on  max over {||e||<=E} cap {|e_j|<=zb}  of  sum_j h_j(e_j),
    given a cellwise envelope. phi(mu) = mu E^2 + sum_j max_m (Hb - mu Esq),
    convex in mu, valid for every mu >= 0. mu = 0 is the pure-box envelope.
    """
    def phi_parts(mu):
        v = Hb - mu * Esq
        idx = v.argmax(axis=1)
        rows = np.arange(Hb.shape[0])
        return float(v[rows, idx].sum()), float(Esq[rows, idx].sum())

    v0, s0 = phi_parts(0.0)
    if s0 <= E * E:
        return base + v0
    lo, hi = 0.0, 1.0
    for _ in range(200):
        _, s = phi_parts(hi)
        if s <= E * E:
            break
        hi *= 2.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        _, s = phi_parts(mid)
        if s > E * E:
            lo = mid
        else:
            hi = mid
    mu = hi
    v, _ = phi_parts(mu)
    return base + mu * E * E + v


# ---------------------------------------------------------------------------
# residual envelopes with the target coordinate pinned
# ---------------------------------------------------------------------------
def region_envelope(r, Z, sig, x, xp, ab, db, pin, e_pin, zO, R, want_max,
                    ncell=20, nsub=6):
    n = len(Z)
    q_pin = float(expit(Z[pin] + sig[pin] * e_pin))
    g_pin = float(I._g(np.array([q_pin]), r, x[pin:pin + 1], xp[pin:pin + 1])[0])

    keep = np.ones(n, bool); keep[pin] = False
    Zk, sk, xk, xpk = Z[keep], sig[keep], x[keep], xp[keep]
    base = float(I._g(expit(Zk), r, xk, xpk).sum())
    zb = min(zO, R)

    if want_max:
        Hb, Esq = _cell_envelope(Zk, sk, xk, xpk, r, zb, True, ncell, nsub)
        rest = _dual_from_cells(Hb, Esq, base, R)
        a = ab[1] if r >= 1 else ab[0]
        return a * (r - 1.0) + g_pin + rest - db[0]
    Hb, Esq = _cell_envelope(Zk, sk, xk, xpk, r, zb, False, ncell, nsub)
    rest = -_dual_from_cells(-Hb, Esq, -base, R)
    a = ab[0] if r >= 1 else ab[1]
    return a * (r - 1.0) + g_pin + rest - db[1]


def _root_increasing(fun, lo=1e-9, hi=1.0, iters=140, grow=2048):
    if fun(lo) >= 0:
        return lo
    nb = 0
    while fun(hi) < 0:
        hi *= 2.0; nb += 1
        if nb > grow or not math.isfinite(hi):
            raise I.NumericalFailure("bracketing budget exhausted")
    llo, lhi = math.log(lo), math.log(hi)
    for _ in range(iters):
        lm = 0.5 * (llo + lhi)
        if fun(math.exp(lm)) < 0:
            llo = lm
        else:
            lhi = lm
        if lhi - llo < 1e-13:
            break
    return math.exp(0.5 * (llo + lhi))


def response_bounds_region(Z, sigma, x, xp, a_bounds, zT, zO, R, targets,
                           delta_bounds=(0.0, 0.0), ncell=20, nsub=6):
    Z = np.asarray(Z, float)
    sig = np.broadcast_to(np.asarray(sigma, float), Z.shape).copy()
    x = np.asarray(x, float); xp = np.asarray(xp, float)
    ab = np.asarray(a_bounds, float); db = np.asarray(delta_bounds, float)

    # Positivity on the superset Q_i, the analogue of the rectangle's
    # a_L + x'l + delta_L > 0: every element must have a unique positive root.
    # q_j is smallest at e_j = -min(zO, R) (target i: -zT) in this file's sign
    # convention. A region that fails the condition is refused, as for the
    # rectangle.
    q_floor = expit(Z - min(zO, R) * sig)
    for i in targets:
        q_low = q_floor.copy()
        q_low[i] = expit(Z[i] - zT * sig[i])
        if not ab[0] + float(x @ q_low) + db[0] > 0:
            raise I.InfeasibleRegion(
                f"region positive post-pool condition fails for target {i}")

    rows = []
    for i in targets:
        rL = _root_increasing(lambda r: region_envelope(
            r, Z, sig, x, xp, ab, db, i, -zT, zO, R, True, ncell, nsub))
        lo = float(I.transport(expit(Z[i] - zT * sig[i]), rL))
        rU = _root_increasing(lambda r: region_envelope(
            r, Z, sig, x, xp, ab, db, i, +zT, zO, R, False, ncell, nsub))
        hi = float(I.transport(expit(Z[i] + zT * sig[i]), rU))
        rows.append({"target_index": int(i),
                     "lower": max(0.0, lo - 1e-10),
                     "upper": min(1.0, hi + 1e-10),
                     "r_lower": rL, "r_upper": rU})
    return {"status": "interval", "targets": rows,
            "region": {"zT": zT, "zO": zO, "R": R}}


# ---------------------------------------------------------------------------
# joint calibration of the region to level 1 - alpha (Monte Carlo)
# ---------------------------------------------------------------------------
def calibrate(n, k, alpha=0.05, tau=1.0, rho=1.0, m=200_000, seed=7,
              _cache={}):
    """
    Family indexed by (tau, rho):
        zT = kappa * tau * z0,  zO = kappa * z0,  R = kappa * rho * R0
    with z0 = Phi^{-1}(1-alpha/2), R0 = sqrt(chi2_n(1-alpha)), and kappa set so
    that P(e in Q) = 1 - alpha exactly (Monte Carlo).

    tau < 1 tightens the target slabs at the expense of the rest.
    rho -> inf removes the ball (jointly calibrated box).
    """
    key = (n, k, alpha, round(tau, 6), round(rho, 6), m, seed)
    if key in _cache:
        return _cache[key]
    rng = np.random.default_rng(seed)
    z0 = float(norm.isf(alpha / 2.0))
    R0 = math.sqrt(chi2.ppf(1.0 - alpha, n))
    e = np.abs(rng.standard_normal((m, n)))
    mT = e[:, :k].max(axis=1)
    mO = e[:, k:].max(axis=1) if n > k else np.zeros(m)
    nr = np.sqrt((e**2).sum(axis=1))
    lo, hi = 0.2, 12.0
    for _ in range(50):
        kap = 0.5 * (lo + hi)
        cov = np.mean((mT <= kap * tau * z0) & (mO <= kap * z0) &
                      (nr <= kap * rho * R0))
        if cov < 1.0 - alpha:
            lo = kap
        else:
            hi = kap
    kap = 0.5 * (lo + hi)
    out = (kap * tau * z0, kap * z0, kap * rho * R0)
    _cache[key] = out
    return out


def bonferroni_z(n, alpha=0.05):
    return float(norm.isf(alpha / (2.0 * n)))
