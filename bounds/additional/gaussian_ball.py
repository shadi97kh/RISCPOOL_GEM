"""The full Gaussian ball at the matched simultaneous level, and the exact
independent rectangle.

Run from the repository root:

    python bounds/additional/gaussian_ball.py pilot       [--vectors 4]
    python bounds/additional/gaussian_ball.py n3          [--workers 10]
    python bounds/additional/gaussian_ball.py rectangle   [--workers 10]
    python bounds/additional/gaussian_ball.py large_n     [--workers 10]
    python bounds/additional/gaussian_ball.py fixed_scale [--workers 10]
    python bounds/additional/gaussian_ball.py table

The ball is ||e||_2^2 <= chi2_n^{-1}(0.95), whose source coverage is exactly
0.95 with no calibration.

``n3`` brackets the exact projection of the ball at n = 3 (cells 0 to 2)
between a certified-feasible inner bound and a branch-and-bound outer bound
built from the paper's sharp bound for a rectangle of source fractions, applied
to sub-boxes (run ``gaussian_ball_n3``). ``rectangle`` is the exact independent
rectangle with z = Phi^{-1}((1 + 0.95^(1/n))/2) and sharp propagation, on all
six cells (run ``independent_rectangle``). ``large_n`` bounds the ball at
n = 12 and 30 (cells 3 to 5) from both sides, between certified-feasible points
and the region code run with z_T = z_O = R = R_n (run
``gaussian_ball_large_n``). ``fixed_scale`` repeats those bounds on cell 4 at
the fixed scale a/S = 0.1 (run ``gaussian_ball_fixed_scale``). ``table`` calls
``gaussian_ball_tables.py``.

``pilot`` runs the whole n = 3 computation on a few observation vectors drawn
from a separate seed stream (key 72), which are not panel vectors, and prints
the time per vector and a projection for the full run. It writes nothing under
results.

The branch and bound is exact in the following sense. Every sub-box is a
rectangle in e, hence a rectangle in q, so the sharp rectangle bound gives the
attained response range over that rectangle; a box the ball cannot reach is
discarded; and the boxes still in the queue always cover the rest of the ball.
The minimum over the queue of the boxes' lower ends is therefore a lower bound
on the exact minimum over the ball, and symmetrically above. A box that lies
entirely inside the ball supplies an attained value as well, so it bounds from
both sides.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import analysis_common as K
import evalcore as core

import argparse
import heapq
import itertools
import json
import math
import time

import numpy as np
from scipy.special import expit
from scipy.stats import chi2, norm

from riscpool import identification as I
from riscpool import identification_reporting as R
from riscpool import region as G

OUTPUT_GUARD = R.OUTPUT_GUARD           # 1e-10, the library's outward widening

# Settings of the n = 3 bracket: stopping tolerance, limit on box evaluations
# and wall-time limit per endpoint search; size of the grid of ball points and
# number of random local starts for the inner bound.
TOL_N3 = 1e-6
MAX_BOXES_N3 = 1200
BUDGET_S_N3 = 20.0
GRID_RADII = 25
GRID_DIRECTIONS = 800
N_LOCAL_STARTS = 10
WIDTH_FLOOR = 1e-12                     # a box narrower than this is not split

N3_CELLS = (0, 1, 2)
LARGE_N_CELLS = (3, 4, 5)
FIXED_SCALE = [0.1, 0.1]


# ---------------------------------------------------------------------------
# the sharp rectangle bound on an arbitrary box in e
# ---------------------------------------------------------------------------
def box_eval(z, sysd, ab, target, eL, eU):
    """The attained response range of target ``target`` over the e-box
    [eL, eU], by the paper's sharp bound for a rectangle of source fractions.

    Returns ``(lo_out, hi_out, lo_in, hi_in)``. The ``_out`` pair uses the
    library's own sign brackets and its outward output guard, exactly as the
    library's sharp report does, so it is an outer bound on the range. The
    ``_in`` pair is the range at the solved roots, which is attained by a
    compatible model whose q lies in the box, so when the box lies inside the
    ball it is also an inner bound.

    Exceptions are propagated: a caller must not silently turn an
    ``InfeasibleRegion`` into a [0, 1] fallback, because a fallback is not a
    bound on this box.
    """
    sigma = sysd["sigma"]
    l = expit(z + sigma * np.asarray(eL, float))
    u = expit(z + sigma * np.asarray(eU, float))
    raw = I.response_bounds_box(l, u, sysd["x"], sysd["xp"], ab, (0.0, 0.0), [target])
    row = raw["targets"][0]
    diag = row["diagnostics"]
    lo_out = float(I.transport(l[target], diag[0]["bracket"][0])) - OUTPUT_GUARD
    hi_out = float(I.transport(u[target], diag[1]["bracket"][1])) + OUTPUT_GUARD
    return (max(0.0, lo_out), min(1.0, hi_out),
            float(row["lower"]), float(row["upper"]))


def min_norm2(eL, eU, mask):
    """Smallest ||e_mask||^2 over the box: 0 in a coordinate that straddles 0."""
    lo, hi = eL[mask], eU[mask]
    m = np.where((lo <= 0) & (hi >= 0), 0.0, np.minimum(np.abs(lo), np.abs(hi)))
    return float(m @ m)


def max_norm2(eL, eU, mask):
    """Largest ||e_mask||^2 over the box."""
    m = np.maximum(np.abs(eL[mask]), np.abs(eU[mask]))
    return float(m @ m)


def tighten(eL, eU, cap, mask, passes=3):
    """Shrink a box to a box that still contains box-intersect-ball.

    For a coordinate j inside the norm cap,
    ``e_j^2 <= cap^2 - sum_{k != j} min_box e_k^2``, so the slab of j can be
    narrowed to that bound; narrowing one coordinate can raise the other
    coordinates' minima, so the propagation is repeated. The result contains
    every point of the original box that satisfies the cap, so the rectangle
    bound on the tightened box is still an outer bound on box-intersect-ball,
    and it is never weaker. Returns ``(eL, eU, empty)``; ``empty`` means the
    box cannot meet the cap at all.
    """
    eL = np.array(eL, float)
    eU = np.array(eU, float)
    cap2 = cap * cap
    idx = np.flatnonzero(mask)
    for _ in range(passes):
        changed = False
        low = np.where((eL[idx] <= 0) & (eU[idx] >= 0), 0.0,
                       np.minimum(np.abs(eL[idx]), np.abs(eU[idx])))
        total = float(low @ low)
        for position, j in enumerate(idx):
            rest = total - low[position] * low[position]
            room = cap2 - rest
            if room < 0.0:
                return eL, eU, True
            bound = math.sqrt(room)
            if eU[j] > bound:
                eU[j] = bound
                changed = True
            if eL[j] < -bound:
                eL[j] = -bound
                changed = True
            if eL[j] > eU[j]:
                return eL, eU, True
        if not changed:
            break
    return eL, eU, False


def branch_and_bound(z, sysd, ab, target, side, root_lo, root_hi, cap, cap_mask,
                     inner, tol, max_boxes, budget_s):
    """Outer bound on one endpoint over {e in [root_lo, root_hi] :
    ||e_cap_mask||_2 <= cap}, by branch and bound on boxes.

    ``side`` is 'lower' (a minimum) or 'upper' (a maximum). ``inner`` is a
    certified-feasible starting value, used only to stop early; the returned
    outer bound does not depend on it being tight.
    """
    want_min = side == "lower"
    root_lo = np.asarray(root_lo, float).copy()
    root_hi = np.asarray(root_hi, float).copy()
    cap2 = cap * cap
    started = time.perf_counter()
    counter = itertools.count()
    heap = []
    boxes = []
    stats = dict(evaluated=0, pruned=0, infeasible=0, numerical_failure=0,
                 unresolved_boxes=0, split_floor=0, inside_ball_boxes=0,
                 tightened=0)
    best_inner = inner

    def push(lo, hi):
        """Evaluate a box and put it on the queue, or prune it."""
        if min_norm2(lo, hi, cap_mask) > cap2:
            stats["pruned"] += 1
            return
        lo, hi, empty = tighten(lo, hi, cap, cap_mask)
        if empty:
            stats["pruned"] += 1
            return
        stats["tightened"] += 1
        try:
            lo_out, hi_out, lo_in, hi_in = box_eval(z, sysd, ab, target, lo, hi)
            stats["evaluated"] += 1
        except I.InfeasibleRegion:
            # The positivity condition of the rectangle bound fails somewhere
            # in this box. That does NOT mean the box holds no feasible model,
            # so the box is kept and split rather than pruned; at the width
            # floor it is recorded as unresolved and bounded outward by [0, 1].
            stats["infeasible"] += 1
            lo_out, hi_out, lo_in, hi_in = 0.0, 1.0, None, None
        except I.NumericalFailure:
            stats["numerical_failure"] += 1
            lo_out, hi_out, lo_in, hi_in = 0.0, 1.0, None, None
        nonlocal best_inner
        if lo_in is not None and max_norm2(lo, hi, cap_mask) <= cap2:
            stats["inside_ball_boxes"] += 1
            value = lo_in if want_min else hi_in
            best_inner = min(best_inner, value) if want_min else max(best_inner, value)
        key = lo_out if want_min else -hi_out
        idx = len(boxes)
        boxes.append((lo, hi, lo_out, hi_out))
        heapq.heappush(heap, (key, next(counter), idx))

    push(root_lo, root_hi)
    reached = False
    while heap:
        key, _, idx = heap[0]
        outer = key if want_min else -key
        gap = (best_inner - outer) if want_min else (outer - best_inner)
        if gap <= tol:
            reached = True
            break
        if stats["evaluated"] >= max_boxes:
            break
        if time.perf_counter() - started >= budget_s:
            break
        heapq.heappop(heap)
        lo, hi, _, _ = boxes[idx]
        width = hi - lo
        width[~np.isfinite(width)] = 0.0
        j = int(np.argmax(width))
        if width[j] <= WIDTH_FLOOR:
            # Cannot be refined any further; keep it as a live box by putting
            # it back under a key that cannot be chosen again.
            stats["split_floor"] += 1
            stats["unresolved_boxes"] += 1
            heapq.heappush(heap, (key, next(counter), idx))
            break
        mid = 0.5 * (lo[j] + hi[j])
        left_hi = hi.copy(); left_hi[j] = mid
        right_lo = lo.copy(); right_lo[j] = mid
        push(lo, left_hi)
        push(right_lo, hi)

    if heap:
        key = heap[0][0]
        outer = key if want_min else -key
    else:
        outer = best_inner
    gap = (best_inner - outer) if want_min else (outer - best_inner)
    return dict(side=side, target=int(target), outer=float(outer),
                inner=float(best_inner), gap=float(gap),
                reached_tolerance=bool(reached), tolerance=tol,
                queue=len(heap), wall_s=time.perf_counter() - started, **stats)


# ---------------------------------------------------------------------------
# the certified-feasible inner bound
# ---------------------------------------------------------------------------
def fibonacci_directions(m):
    """``m`` deterministic directions on the unit sphere in R^3."""
    i = np.arange(m, dtype=float) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / m)
    theta = math.pi * (1.0 + math.sqrt(5.0)) * i
    return np.column_stack((np.cos(theta) * np.sin(phi),
                            np.sin(theta) * np.sin(phi),
                            np.cos(phi)))


def ball_grid(n, radius, radii=GRID_RADII, directions=GRID_DIRECTIONS):
    """A deterministic dense grid of ball points, with no random seed.

    ``radii`` shells at radius * j / radii times ``directions`` Fibonacci
    directions, plus the 2n axis points at the surface and the centre.
    """
    if n != 3:
        raise ValueError("the dense ball grid is written for n = 3")
    d = fibonacci_directions(directions)
    r = radius * (np.arange(1, radii + 1, dtype=float) / radii)
    E = (r[:, None, None] * d[None, :, :]).reshape(-1, n)
    axis = np.zeros((2 * n, n))
    for j in range(n):
        axis[2 * j, j] = radius
        axis[2 * j + 1, j] = -radius
    return np.vstack((np.zeros((1, n)), axis, E))


def clip_to_slabs(E, slab_lo, slab_hi):
    """Clip grid points into the slabs. Clipping cannot raise the 2-norm, so a
    clipped ball point is still in the ball."""
    return np.clip(E, slab_lo, slab_hi)


def grid_inner(z, sysd, ab, ids, radius, slab_lo=None, slab_hi=None):
    """Best certified-feasible value per (target, side) from the dense grid.

    The grid is scored with ``core.responses_batch``, which is batch independent,
    and each winning point is then re-evaluated exactly by
    ``core.feasible_value``, which also repairs it into the ball; only the
    re-evaluated value is used as a bound.
    """
    n = sysd["n"]
    E = ball_grid(n, radius)
    if slab_lo is not None:
        E = clip_to_slabs(E, slab_lo, slab_hi)
    scales = [float(ab[0])] if ab[0] == ab[1] else [float(ab[0]), float(ab[1])]
    best = {}
    for target in ids:
        best[target] = dict(lower=(math.inf, None, None),
                            upper=(-math.inf, None, None))
    for a in scales:
        _, resp = core.responses_batch(E, a, z, sysd["sigma"], sysd["x"], sysd["xp"])
        for target in ids:
            column = resp[:, target]
            k_lo = int(np.argmin(column))
            k_hi = int(np.argmax(column))
            if column[k_lo] < best[target]["lower"][0]:
                best[target]["lower"] = (float(column[k_lo]), E[k_lo], a)
            if column[k_hi] > best[target]["upper"][0]:
                best[target]["upper"] = (float(column[k_hi]), E[k_hi], a)
    out = {}
    for target in ids:
        out[target] = {}
        for side in ("lower", "upper"):
            _, e, a = best[target][side]
            value, e_ok, a_ok = core.feasible_value(z, sysd, ab, target, e, a,
                                                  radius=radius)
            out[target][side] = dict(value=value, e=[float(v) for v in e_ok],
                                     a=float(a_ok), source="grid")
    return out, len(E)


def refine_inner(z, sysd, ab, target, side, radius, cell, fi, rep, seed_e,
                 starts=N_LOCAL_STARTS, slab=None):
    """Local refinement of one endpoint from the best grid point and from
    ``starts`` random starts, every accepted value re-validated as feasible."""
    cutoff = radius * radius
    sign = 1.0 if side == "lower" else -1.0
    best = None
    scale = list(np.asarray(ab, float) / sysd["S"])
    candidates = [(np.asarray(seed_e, float),
                   float(np.sqrt(scale[0] * scale[1])) if scale[0] != scale[1]
                   else scale[0])]
    candidates += core.random_starts(cell, fi, rep, target,
                                   0 if side == "lower" else 1, sysd["n"], scale,
                                   key=K.STREAM_KEY * 1000 + K.SUB_START,
                                   count=starts)
    tried = failed = 0
    for e0, a_ratio in candidates:
        tried += 1
        try:
            t0 = core.start_t0(z, sysd, e0, a_ratio)
            fit = core.slsqp_extremum(z, sysd["sigma"], sysd["x"], sysd["xp"], ab,
                                    target, sign, t0, cutoff)
        except (I.InfeasibleRegion, I.NumericalFailure, I.InvalidInput,
                ValueError, FloatingPointError):
            failed += 1
            continue
        if not fit.get("success"):
            failed += 1
        # ``parameters`` is the optimizer's own vector t = [e (n), log(a/S), log r]
        # (evalcore.slsqp_extremum), so the start and the result are read the
        # same way the original optimizer records them.
        params = np.asarray(fit["parameters"], float)
        e_fit = params[:sysd["n"]]
        a_fit = float(sysd["S"] * math.exp(params[sysd["n"]]))
        if slab is not None and np.any(np.abs(e_fit) > slab + 1e-12):
            continue
        try:
            value, _, _ = core.feasible_value(z, sysd, ab, target, e_fit, a_fit,
                                            radius=radius)
        except (I.InfeasibleRegion, I.NumericalFailure, I.InvalidInput):
            failed += 1
            continue
        if best is None or (side == "lower" and value < best) or \
           (side == "upper" and value > best):
            best = value
    return best, dict(starts_tried=tried, starts_failed=failed)


# ---------------------------------------------------------------------------
# n = 3: bracket of the exact projection
# ---------------------------------------------------------------------------
def n3_vector(cell, fi, rep, key=core.KEY_PANEL, scale=None,
              tol=TOL_N3, max_boxes=MAX_BOXES_N3, budget_s=BUDGET_S_N3):
    sysd = core.system(cell, fi)
    z = core.observation(cell, fi, rep, key)
    ab = sysd["ab"] if scale is None else core.scaled_ab(sysd, scale)
    ids = sysd["ids"]
    n = sysd["n"]
    radius = core.R_ball(n)

    t0 = time.perf_counter()
    inner, grid_points = grid_inner(z, sysd, ab, ids, radius)
    grid_wall = time.perf_counter() - t0

    endpoints, lowers, uppers = {}, [], []
    refine_diag = {}
    for target in ids:
        row = {}
        for side in ("lower", "upper"):
            seed = inner[target][side]["e"]
            value, diag = refine_inner(z, sysd, ab, target, side, radius,
                                       cell, fi, rep, seed)
            refine_diag[f"{target}:{side}"] = diag
            start = inner[target][side]["value"]
            if value is not None:
                start = min(start, value) if side == "lower" else max(start, value)
            slab_lo = np.full(n, -radius)
            slab_hi = np.full(n, radius)
            bb = branch_and_bound(z, sysd, ab, target, side, slab_lo, slab_hi,
                                  radius, np.ones(n, bool), start, tol,
                                  max_boxes, budget_s)
            bb["inner_grid"] = inner[target][side]["value"]
            bb["inner_refined"] = value
            row[side] = bb
        endpoints[str(target)] = row
        lowers.append(row["lower"]["outer"])
        uppers.append(row["upper"]["outer"])

    # The reported ball interval is the outer bracket, so it is a valid
    # 0.95-source-coverage interval whatever the optimization gap.
    report = core.make_report(ids, lowers, uppers)
    scored = core.score("ball_outer_bb", report, sysd["truth"])
    inner_report = core.make_report(
        ids, [endpoints[str(t)]["lower"]["inner"] for t in ids],
        [endpoints[str(t)]["upper"]["inner"] for t in ids])
    scored_inner = core.score("ball_inner", inner_report, sysd["truth"])

    gaps = [endpoints[str(t)][s]["gap"] for t in ids for s in ("lower", "upper")]
    reached = [endpoints[str(t)][s]["reached_tolerance"]
               for t in ids for s in ("lower", "upper")]
    return dict(endpoints=endpoints, arms={"ball_outer_bb": scored,
                                           "ball_inner": scored_inner},
                grid_points=grid_points, grid_wall_s=grid_wall,
                refine=refine_diag,
                max_gap=max(gaps), gaps=gaps,
                endpoints_at_tolerance=int(sum(reached)),
                endpoints_total=len(reached), radius=radius)


def work_n3(args):
    cell, fi, rep = args
    sysd = core.system(cell, fi)
    z = core.observation(cell, fi, rep, core.KEY_PANEL)
    out = n3_vector(cell, fi, rep)
    # The exact independent rectangle on the same vector, at no extra cost.
    z_indep = indep_z(sysd["n"])
    report = core.arm_sharp_cal(z, sysd, sysd["ab"], z_indep)
    out["arms"]["rect_indep"] = core.score("rect_indep", report, sysd["truth"])
    out["arms"]["rect_indep"]["z"] = z_indep
    out.update(id=core.vector_id(cell, fi, rep), cell=cell, fixture=fi,
               replicate=rep, n=sysd["n"], sigma=sysd["sigma"],
               noise_key=core.KEY_PANEL, targets=list(sysd["ids"]),
               truth=[float(v) for v in sysd["truth"]],
               arm_order=["ball_inner", "ball_outer_bb", "rect_indep"],
               elapsed_s=0.0, cpu_s=0.0)
    return out


def n3_items():
    return [(core.vector_id(c, fi, rep), (c, fi, rep))
            for c in N3_CELLS for fi in K.FIXTURES for rep in K.REPS]


# ---------------------------------------------------------------------------
# the exact independent rectangle
# ---------------------------------------------------------------------------
def indep_z(n):
    """z = Phi^{-1}((1 + 0.95^(1/n))/2): the per-coordinate two-sided level that
    makes n independent intervals hold simultaneously with probability exactly
    0.95 when the n errors are independent."""
    level = (1.0 + (1.0 - core.ALPHA) ** (1.0 / n)) / 2.0
    return float(norm.ppf(level))


def work_rectangle(args):
    cell, fi, rep = args
    sysd = core.system(cell, fi)
    z = core.observation(cell, fi, rep, core.KEY_PANEL)
    z_indep = indep_z(sysd["n"])
    report, wall, cpu = core.timed(
        lambda: core.arm_sharp_cal(z, sysd, sysd["ab"], z_indep))
    scored = core.score("rect_indep", report, sysd["truth"], wall, cpu)
    scored["z"] = z_indep
    e_true = core.true_error(sysd, z)
    return dict(id=core.vector_id(cell, fi, rep), cell=cell, fixture=fi,
                replicate=rep, n=sysd["n"], sigma=sysd["sigma"],
                noise_key=core.KEY_PANEL, targets=list(sysd["ids"]),
                truth=[float(v) for v in sysd["truth"]],
                arm_order=["rect_indep"], arms={"rect_indep": scored},
                source=dict(in_rect_indep=bool(
                    np.all(np.abs(e_true) <= z_indep))),
                elapsed_s=wall, cpu_s=cpu)


def rectangle_items():
    return [(core.vector_id(c, fi, rep), (c, fi, rep))
            for c in K.CELLS for fi in K.FIXTURES for rep in K.REPS]


# ---------------------------------------------------------------------------
# n = 12 and 30: bounds from both sides
# ---------------------------------------------------------------------------
def large_n_vector(cell, fi, rep, key=core.KEY_PANEL, scale=None):
    sysd = core.system(cell, fi)
    z = core.observation(cell, fi, rep, key)
    ab = sysd["ab"] if scale is None else core.scaled_ab(sysd, scale)
    ids, n = sysd["ids"], sysd["n"]
    radius = core.R_ball(n)

    # Certified-feasible lower bound on the exact ball width.
    certified, diag = {}, {}
    for target in ids:
        row = {}
        for side, sign in (("lower", -1.0), ("upper", +1.0)):
            axis = np.zeros(n)
            axis[target] = sign * radius
            values = []
            for a in ({float(ab[0])} | {float(ab[1])}):
                value, _, _ = core.feasible_value(z, sysd, ab, target, axis, a,
                                                radius=radius)
                values.append(value)
            best = min(values) if side == "lower" else max(values)
            refined, rdiag = refine_inner(z, sysd, ab, target, side, radius,
                                          cell, fi, rep, axis)
            diag[f"{target}:{side}"] = rdiag
            if refined is not None:
                best = min(best, refined) if side == "lower" else max(best, refined)
            row[side] = best
        certified[str(target)] = row

    inner_report = core.make_report(
        ids, [certified[str(t)]["lower"] for t in ids],
        [certified[str(t)]["upper"] for t in ids])
    scored_inner = core.score("ball_inner", inner_report, sysd["truth"])

    outer_report, outer_diag = core.ball_outer(z, sysd, ab, 1)
    scored_outer = core.score("ball_outer_region", outer_report, sysd["truth"])
    scored_outer["diag_status"] = outer_diag["status"]

    sharp = core.arm_sharp(z, sysd, ab)
    scored_sharp = core.score("sharp", sharp, sysd["truth"])
    z_indep = indep_z(n)
    rect = core.arm_sharp_cal(z, sysd, ab, z_indep)
    scored_rect = core.score("rect_indep", rect, sysd["truth"])
    scored_rect["z"] = z_indep

    # Per (target) verdicts against the sharp Bonferroni width.
    verdicts = {}
    for k, target in enumerate(ids):
        w_sharp = (sharp["targets"][k]["upper"] - sharp["targets"][k]["lower"])
        w_inner = certified[str(target)]["upper"] - certified[str(target)]["lower"]
        w_outer = (outer_report["targets"][k]["upper"]
                   - outer_report["targets"][k]["lower"])
        if w_inner > w_sharp:
            verdict = "ball provably wider"
        elif w_outer < w_sharp:
            verdict = "ball provably narrower"
        else:
            verdict = "undecided"
        verdicts[str(target)] = dict(width_sharp=w_sharp, width_ball_inner=w_inner,
                                     width_ball_outer=w_outer, verdict=verdict)
    return dict(certified=certified, verdicts=verdicts, refine=diag,
                radius=radius,
                arms={"ball_inner": scored_inner,
                      "ball_outer_region": scored_outer,
                      "sharp": scored_sharp, "rect_indep": scored_rect})


def work_large_n(args):
    cell, fi, rep = args
    sysd = core.system(cell, fi)
    out = large_n_vector(cell, fi, rep)
    out.update(id=core.vector_id(cell, fi, rep), cell=cell, fixture=fi,
               replicate=rep, n=sysd["n"], sigma=sysd["sigma"],
               noise_key=core.KEY_PANEL, targets=list(sysd["ids"]),
               truth=[float(v) for v in sysd["truth"]],
               arm_order=["ball_inner", "ball_outer_region", "sharp", "rect_indep"],
               elapsed_s=0.0, cpu_s=0.0)
    return out


def large_n_items():
    return [(core.vector_id(c, fi, rep), (c, fi, rep))
            for c in LARGE_N_CELLS for fi in K.FIXTURES for rep in K.REPS]


# ---------------------------------------------------------------------------
# cell 4 at the fixed scale a/S = 0.1
# ---------------------------------------------------------------------------
def work_fixed_scale(args):
    cell, fi, rep = args
    sysd = core.system(cell, fi)
    z = core.observation(cell, fi, rep, core.KEY_PANEL)
    ab = core.scaled_ab(sysd, FIXED_SCALE)
    out = large_n_vector(cell, fi, rep, scale=FIXED_SCALE)
    region = core.arm_region(z, sysd, ab,
                             core.region_rules(sysd["n"])["plugin"]["box"])
    out["arms"]["region"] = core.score("region", region, sysd["truth"])
    (prof, pdiag) = core.arm_profile(z, sysd, ab, FIXED_SCALE, core.CUT_PROFILE)
    out["arms"]["profile"] = core.score("profile", prof, sysd["truth"])
    out["arms"]["profile"]["diag"] = pdiag
    out.update(id=core.vector_id(cell, fi, rep), cell=cell, fixture=fi,
               replicate=rep, n=sysd["n"], sigma=sysd["sigma"],
               noise_key=core.KEY_PANEL, scale=FIXED_SCALE,
               targets=list(sysd["ids"]),
               truth=[float(v) for v in sysd["truth"]],
               arm_order=["ball_inner", "ball_outer_region", "sharp",
                          "rect_indep", "region", "profile"],
               elapsed_s=0.0, cpu_s=0.0)
    return out


def fixed_scale_items():
    return [(core.vector_id(4, fi, rep), (4, fi, rep))
            for fi in K.FIXTURES for rep in K.REPS]


# Command-line stage -> name of the run it writes.
RUN_OF = {"n3": "gaussian_ball_n3",
          "rectangle": "independent_rectangle",
          "large_n": "gaussian_ball_large_n",
          "fixed_scale": "gaussian_ball_fixed_scale"}


def registered(run):
    """``(items, work, extra, warmup)`` of the run named ``run``. Used by
    ``do_run`` and by verify_records.py, so both execute the same code."""
    table = {RUN_OF["n3"]: (n3_items, work_n3, dict(stage="n3")),
             RUN_OF["rectangle"]: (rectangle_items, work_rectangle,
                                   dict(stage="rectangle")),
             RUN_OF["large_n"]: (large_n_items, work_large_n, dict(stage="large_n")),
             RUN_OF["fixed_scale"]: (fixed_scale_items, work_fixed_scale,
                                     dict(stage="fixed_scale", scale=FIXED_SCALE))}
    items, work, extra = table[run]
    return items(), work, K.run_extra("gaussian_ball", **extra), core.warm_caches


def do_run(stage, workers):
    run = RUN_OF[stage]
    items, work, extra, warmup = registered(run)
    core.run_records(run, items, work, workers,
                     extra_manifest=extra, warmup=warmup)


# ---------------------------------------------------------------------------
# pilot
# ---------------------------------------------------------------------------
def do_pilot(vectors):
    core.warm_caches()
    rows = []
    for cell in N3_CELLS:
        for rep in range(vectors):
            t0 = time.perf_counter()
            out = n3_vector(cell, 0, rep, key=core.KEY_PILOT)
            wall = time.perf_counter() - t0
            gaps = out["gaps"]
            rows.append(dict(cell=cell, rep=rep, wall_s=wall,
                             grid_wall_s=out["grid_wall_s"],
                             max_gap=out["max_gap"],
                             at_tolerance=out["endpoints_at_tolerance"],
                             boxes=[out["endpoints"][t][s]["evaluated"]
                                    for t in out["endpoints"] for s in ("lower", "upper")],
                             inner_le_outer=all(
                                 out["endpoints"][t]["lower"]["inner"]
                                 >= out["endpoints"][t]["lower"]["outer"] - 1e-12
                                 and out["endpoints"][t]["upper"]["inner"]
                                 <= out["endpoints"][t]["upper"]["outer"] + 1e-12
                                 for t in out["endpoints"])))
            print(f"cell {cell} rep {rep}: {wall:7.2f} s  grid {out['grid_wall_s']:5.2f} s  "
                  f"max gap {out['max_gap']:.3e}  at tolerance "
                  f"{out['endpoints_at_tolerance']}/4  boxes {rows[-1]['boxes']}  "
                  f"inner inside outer {rows[-1]['inner_le_outer']}")
    total = sum(r["wall_s"] for r in rows)
    print(f"\n{len(rows)} pilot vectors, {total:.1f} s, "
          f"{total / len(rows):.2f} s per vector")
    print(f"projected n3 run (3,000 vectors, 10 workers): "
          f"{3000 * total / len(rows) / 10 / 60:.1f} min wall, "
          f"{3000 * total / len(rows) / 3600:.2f} h CPU")
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("pilot", *RUN_OF, "table"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--vectors", type=int, default=4)
    args = ap.parse_args()
    if args.command == "pilot":
        do_pilot(args.vectors)
        return 0
    if args.command in RUN_OF:
        do_run(args.command, args.workers)
        print(f"{args.command} finished")
        return 0
    import gaussian_ball_tables as T
    T.main()
    return 0


if __name__ == "__main__":
    sys.exit(main())
