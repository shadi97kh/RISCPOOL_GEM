"""Width added by each relaxation of the jointly calibrated region, at n = 3.

Run from the repository root:

    python bounds/additional/relaxation_analysis.py run   [--workers 10]
    python bounds/additional/relaxation_analysis.py table

The interval the library reports for the region Q is reached from the exact
extrema over Q by three relaxations. Four quantities are computed for each
endpoint, once with the plug-in constants and once with those of the
conservative calibration (read from ``results/conservative_constants.json``,
which ``conservative_calibration.py calibrate`` writes):

  (i)   the exact extrema over Q, with no pinning, by the branch and bound of
        ``gaussian_ball.py`` with boxes pruned against Q;
  (ii)  the exact extrema over the product superset Q_i of the paper, with the
        target pinned at its extreme value, by the same branch and bound on
        the competitor block;
  (iii) the Lagrangian dual of the coupled envelope with every inner
        univariate maximum solved to 1e-10 and no cellwise padding;
  (iv)  the implemented padded dual, which is the region interval as the
        library reports it.

The three relaxation steps are then Q to Q_i, Q_i to the dual, and the dual to
its padding. (i) must lie inside (ii) inside (iii) inside (iv); any violation
beyond tolerance is reported rather than excluded.

The vectors are chosen by rule and not by outcome: the 12 vectors with ids
c:fi:0 for c in {0, 1, 2} and fi in {0, 1, 2, 3}, both targets and both
endpoints of each, that is 48 endpoints per calibration.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import analysis_common as K
import evalcore as core

import argparse
import json
import math
import time

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from riscpool import identification as I
from riscpool import region as G

import conservative_calibration as A
import gaussian_ball as B

RUN = "relaxation_analysis"
RULES = ("plugin", "conservative")     # the two calibrations of the region

TOL = 1e-9                     # stopping tolerance of the branch and bound
MAX_BOXES = 40_000             # the binding limit: box evaluations per search
BUDGET_S = 3600.0              # wall-time safety net per search; does not bind
INNER_GRID = 20_001
INNER_REFINE_TOL = 1e-10
VECTOR_CELLS = (0, 1, 2)
VECTOR_FIXTURES = (0, 1, 2, 3)
VECTOR_REP = 0
OUTPUT_GUARD = 1e-10            # the guard response_bounds_region itself applies


def vector_items():
    return [(f"{c}:{fi}:{VECTOR_REP}:{rule}", (c, fi, VECTOR_REP, rule))
            for c in VECTOR_CELLS for fi in VECTOR_FIXTURES
            for rule in RULES]


def box_for(rule, n):
    """The region constants of a calibration, 'plugin' or 'conservative'."""
    if rule == "plugin":
        return tuple(float(v) for v in core.region_rules(n)["plugin"]["box"])
    cal = core.read_json(K.out_json(A.CONSTANTS))
    return tuple(float(v) for v in cal["per_n"][str(n)]["box_conservative"])


# ---------------------------------------------------------------------------
# (iii) the Lagrangian dual with exact inner maxima and no padding
# ---------------------------------------------------------------------------
def _h_on_grid(Zk, sk, xk, xpk, r, grid):
    """h_j(e) = g_j(q_j(e); r) - g_j(q_j(0); r) on a common grid, shape (m, G)."""
    t = expit(Zk[:, None] + sk[:, None] * grid[None, :])
    h = xpk[:, None] * (r * t / (1.0 - t + r * t)) - xk[:, None] * t
    t0 = expit(Zk)
    h0 = xpk * (r * t0 / (1.0 - t0 + r * t0)) - xk * t0
    return h - h0[:, None]


def _h_scalar(Zj, sj, xj, xpj, r, e):
    t = expit(Zj + sj * e)
    t0 = expit(Zj)
    return (xpj * (r * t / (1.0 - t + r * t)) - xj * t
            - (xpj * (r * t0 / (1.0 - t0 + r * t0)) - xj * t0))


def _inner_max(Zj, sj, xj, xpj, r, mu, zb, grid, h_row, sign):
    """max over |e| <= zb of sign * h_j(e) - mu e^2, solved to INNER_REFINE_TOL.

    The grid locates the basin; golden section on the bracketing subinterval
    refines it. No cellwise padding is added, so this is the dual with its
    inner problems solved rather than bounded, which is the point of (iii).
    """
    values = sign * h_row - mu * grid * grid
    k = int(np.argmax(values))
    lo = grid[max(0, k - 1)]
    hi = grid[min(len(grid) - 1, k + 1)]
    best = float(values[k])

    def f(e):
        return sign * _h_scalar(Zj, sj, xj, xpj, r, e) - mu * e * e

    # golden section on [lo, hi]
    invphi = (math.sqrt(5.0) - 1.0) / 2.0
    a, b = lo, hi
    c = b - invphi * (b - a)
    d = a + invphi * (b - a)
    fc, fd = f(c), f(d)
    while b - a > INNER_REFINE_TOL:
        if fc > fd:
            b, d, fd = d, c, fc
            c = b - invphi * (b - a)
            fc = f(c)
        else:
            a, c, fc = c, d, fd
            d = a + invphi * (b - a)
            fd = f(d)
    refined = max(fc, fd, f(0.5 * (a + b)))
    return max(best, float(refined))


def exact_dual_envelope(r, Z, sig, x, xp, ab, db, pin, e_pin, zO, R, want_max,
                        grid=None, mu_iters=45):
    """``G.region_envelope`` with the inner maxima solved instead of padded."""
    n = len(Z)
    q_pin = float(expit(Z[pin] + sig[pin] * e_pin))
    g_pin = float(I._g(np.array([q_pin]), r, x[pin:pin + 1], xp[pin:pin + 1])[0])
    keep = np.ones(n, bool)
    keep[pin] = False
    Zk, sk, xk, xpk = Z[keep], sig[keep], x[keep], xp[keep]
    base = float(I._g(expit(Zk), r, xk, xpk).sum())
    zb = min(zO, R)
    if grid is None:
        grid = np.linspace(-zb, zb, INNER_GRID)
    sign = 1.0 if want_max else -1.0
    h = _h_on_grid(Zk, sk, xk, xpk, r, grid)

    def phi(mu):
        """mu R^2 + sum_j max_{|e| <= zb} [sign h_j(e) - mu e^2], and the
        squared norm of the maximizers, which drives the bisection in mu."""
        values = sign * h - mu * (grid * grid)[None, :]
        k = np.argmax(values, axis=1)
        total = 0.0
        norm2 = 0.0
        for j in range(h.shape[0]):
            total += _inner_max(Zk[j], sk[j], xk[j], xpk[j], r, mu, zb, grid,
                                h[j], sign)
            norm2 += float(grid[k[j]] ** 2)
        return mu * R * R + total, norm2

    v0, s0 = phi(0.0)
    if s0 <= R * R:
        rest_signed = v0
    else:
        lo, hi = 0.0, 1.0
        for _ in range(200):
            _, s = phi(hi)
            if s <= R * R:
                break
            hi *= 2.0
        for _ in range(mu_iters):
            mid = 0.5 * (lo + hi)
            _, s = phi(mid)
            if s > R * R:
                lo = mid
            else:
                hi = mid
        rest_signed, _ = phi(hi)
    rest = base + rest_signed if want_max else -(-base + rest_signed)
    if want_max:
        a = ab[1] if r >= 1 else ab[0]
        return a * (r - 1.0) + g_pin + rest - db[0]
    a = ab[0] if r >= 1 else ab[1]
    return a * (r - 1.0) + g_pin + rest - db[1]


def exact_dual_interval(z, sysd, ab, target, box):
    """(iii): the region interval with the exact, unpadded dual."""
    Z = np.asarray(z, float)
    sig = np.broadcast_to(np.asarray(sysd["sigma"], float), Z.shape).copy()
    x, xp = sysd["x"], sysd["xp"]
    db = np.array([0.0, 0.0])
    zT, zO, R = box
    rL = G._root_increasing(lambda r: exact_dual_envelope(
        r, Z, sig, x, xp, np.asarray(ab, float), db, target, -zT, zO, R, True))
    lo = float(I.transport(expit(Z[target] - zT * sig[target]), rL))
    rU = G._root_increasing(lambda r: exact_dual_envelope(
        r, Z, sig, x, xp, np.asarray(ab, float), db, target, +zT, zO, R, False))
    hi = float(I.transport(expit(Z[target] + zT * sig[target]), rU))
    return dict(lower=max(0.0, lo - OUTPUT_GUARD), upper=min(1.0, hi + OUTPUT_GUARD),
                r_lower=rL, r_upper=rU)


# ---------------------------------------------------------------------------
# (i) and (ii): exact extrema by branch and bound
# ---------------------------------------------------------------------------
def exact_over_Q(z, sysd, ab, ids, target, side, box, tol=TOL,
                 max_boxes=MAX_BOXES, budget_s=BUDGET_S):
    """(i): the exact extremum over Q itself, with no pinning."""
    n = sysd["n"]
    zT, zO, R = box
    slab = np.full(n, zO)
    for i in ids:
        slab[i] = zT
    inner, _ = B.grid_inner(z, sysd, ab, [target], min(R, float(slab.max())),
                            slab_lo=-slab, slab_hi=slab)
    start = inner[target][side]["value"]
    refined, _ = B.refine_inner(z, sysd, ab, target, side, R, sysd["cell"],
                                sysd["fi"], VECTOR_REP, inner[target][side]["e"],
                                slab=slab)
    if refined is not None:
        start = min(start, refined) if side == "lower" else max(start, refined)
    out = B.branch_and_bound(z, sysd, ab, target, side, -slab, slab, R,
                             np.ones(n, bool), start, tol, max_boxes, budget_s)
    out["set"] = "Q"
    return out


def exact_over_Qi(z, sysd, ab, target, side, box, tol=TOL,
                  max_boxes=MAX_BOXES, budget_s=BUDGET_S):
    """(ii): the exact extremum over the product superset Q_i, target pinned."""
    n = sysd["n"]
    zT, zO, R = box
    pin = -zT if side == "lower" else +zT
    lo = np.full(n, -zO)
    hi = np.full(n, zO)
    lo[target] = hi[target] = pin
    mask = np.ones(n, bool)
    mask[target] = False          # the cap of Q_i is on the competitors only
    inner, _ = B.grid_inner(z, sysd, ab, [target], R, slab_lo=lo, slab_hi=hi)
    start = inner[target][side]["value"]
    out = B.branch_and_bound(z, sysd, ab, target, side, lo, hi, R, mask,
                             start, tol, max_boxes, budget_s)
    out["set"] = "Q_i"
    out["pin"] = pin
    return out


# ---------------------------------------------------------------------------
# one observation vector with one calibration
# ---------------------------------------------------------------------------
def work_vector(args):
    cell, fi, rep, rule = args
    sysd = core.system(cell, fi)
    sysd["cell"], sysd["fi"] = cell, fi
    z = core.observation(cell, fi, rep, core.KEY_PANEL)
    ab, ids, n = sysd["ab"], sysd["ids"], sysd["n"]
    box = box_for(rule, n)

    shipped = G.response_bounds_region(z, sysd["sigma"], sysd["x"], sysd["xp"],
                                       ab, box[0], box[1], box[2], ids)
    sharp = core.arm_sharp(z, sysd, ab)

    per_target = {}
    for k, target in enumerate(ids):
        t0 = time.perf_counter()
        exact_q = {side: exact_over_Q(z, sysd, ab, ids, target, side, box)
                   for side in ("lower", "upper")}
        t1 = time.perf_counter()
        exact_qi = {side: exact_over_Qi(z, sysd, ab, target, side, box)
                    for side in ("lower", "upper")}
        t2 = time.perf_counter()
        dual = exact_dual_interval(z, sysd, ab, target, box)
        t3 = time.perf_counter()
        shipped_row = shipped["targets"][k]
        sharp_row = sharp["targets"][k]

        levels = {
            "i_Q": dict(lower=exact_q["lower"]["outer"], upper=exact_q["upper"]["outer"],
                        lower_inner=exact_q["lower"]["inner"],
                        upper_inner=exact_q["upper"]["inner"],
                        gap_lower=exact_q["lower"]["gap"],
                        gap_upper=exact_q["upper"]["gap"],
                        at_tolerance=[exact_q["lower"]["reached_tolerance"],
                                      exact_q["upper"]["reached_tolerance"]],
                        boxes=[exact_q["lower"]["evaluated"],
                               exact_q["upper"]["evaluated"]],
                        wall_s=[exact_q["lower"]["wall_s"],
                                exact_q["upper"]["wall_s"]]),
            "ii_Qi": dict(lower=exact_qi["lower"]["outer"],
                          upper=exact_qi["upper"]["outer"],
                          lower_inner=exact_qi["lower"]["inner"],
                          upper_inner=exact_qi["upper"]["inner"],
                          gap_lower=exact_qi["lower"]["gap"],
                          gap_upper=exact_qi["upper"]["gap"],
                          at_tolerance=[exact_qi["lower"]["reached_tolerance"],
                                        exact_qi["upper"]["reached_tolerance"]],
                          boxes=[exact_qi["lower"]["evaluated"],
                                 exact_qi["upper"]["evaluated"]],
                          wall_s=[exact_qi["lower"]["wall_s"],
                                  exact_qi["upper"]["wall_s"]]),
            "iii_dual": dict(lower=dual["lower"], upper=dual["upper"]),
            "iv_padded": dict(lower=shipped_row["lower"], upper=shipped_row["upper"]),
        }
        for name, row in levels.items():
            row["width"] = row["upper"] - row["lower"]

        order = ["i_Q", "ii_Qi", "iii_dual", "iv_padded"]
        nesting = []
        for a, b in zip(order, order[1:]):
            nesting.append(dict(
                step=f"{a} -> {b}",
                lower_moves_down=levels[b]["lower"] - levels[a]["lower"],
                upper_moves_up=levels[b]["upper"] - levels[a]["upper"],
                width_expansion=levels[b]["width"] - levels[a]["width"],
                width_expansion_pct=(100.0 * (levels[b]["width"] - levels[a]["width"])
                                     / levels[a]["width"]
                                     if levels[a]["width"] > 0 else None),
                nested=bool(levels[b]["lower"] <= levels[a]["lower"] + TOL
                            and levels[b]["upper"] >= levels[a]["upper"] - TOL)))
        w_sharp = sharp_row["upper"] - sharp_row["lower"]
        per_target[str(target)] = dict(
            levels=levels, nesting=nesting,
            sharp=dict(lower=sharp_row["lower"], upper=sharp_row["upper"],
                       width=w_sharp),
            Q_beats_sharp=bool(levels["i_Q"]["width"] < w_sharp),
            shipped_beats_sharp=bool(levels["iv_padded"]["width"] < w_sharp),
            advantage_total=w_sharp - levels["i_Q"]["width"],
            advantage_kept=w_sharp - levels["iv_padded"]["width"],
            advantage_given_up=(levels["iv_padded"]["width"] - levels["i_Q"]["width"]),
            share_given_up=((levels["iv_padded"]["width"] - levels["i_Q"]["width"])
                            / (w_sharp - levels["i_Q"]["width"])
                            if w_sharp - levels["i_Q"]["width"] > 0 else None),
            seconds=dict(exact_Q=t1 - t0, exact_Qi=t2 - t1, dual=t3 - t2))
    return dict(id=f"{cell}:{fi}:{rep}:{rule}", cell=cell, fixture=fi,
                replicate=rep, rule=rule, n=n, sigma=sysd["sigma"],
                box=[float(v) for v in box], targets=list(ids),
                truth=[float(v) for v in sysd["truth"]],
                per_target=per_target, elapsed_s=0.0, cpu_s=0.0)


def do_run(workers):
    core.run_records(
        RUN, vector_items(), work_vector, workers,
        extra_manifest=K.run_extra(
            "relaxation_analysis",
            selection="c:fi:0 for c in {0,1,2}, fi in {0,1,2,3}",
            tolerance=TOL, max_boxes=MAX_BOXES, budget_s=BUDGET_S,
            input_files=[str(K.out_json(A.CONSTANTS))]),
        warmup=core.warm_caches)


def do_table():
    records = [r for r in core.load_records(RUN)
               if r.get("status") == "OK"]
    rows, violations, gaps, stops = [], [], [], []
    for rec in records:
        for target, row in rec["per_target"].items():
            entry = dict(id=rec["id"], cell=rec["cell"], fixture=rec["fixture"],
                         rule=rec["rule"], target=int(target),
                         width_Q=row["levels"]["i_Q"]["width"],
                         width_Qi=row["levels"]["ii_Qi"]["width"],
                         width_dual=row["levels"]["iii_dual"]["width"],
                         width_padded=row["levels"]["iv_padded"]["width"],
                         width_sharp=row["sharp"]["width"],
                         Q_beats_sharp=row["Q_beats_sharp"],
                         shipped_beats_sharp=row["shipped_beats_sharp"],
                         share_given_up=row["share_given_up"])
            for step in row["nesting"]:
                entry[step["step"]] = step["width_expansion"]
                entry[step["step"] + " %"] = step["width_expansion_pct"]
                if not step["nested"]:
                    violations.append(dict(id=rec["id"], target=int(target), **step))
            gaps += [row["levels"]["i_Q"]["gap_lower"], row["levels"]["i_Q"]["gap_upper"],
                     row["levels"]["ii_Qi"]["gap_lower"], row["levels"]["ii_Qi"]["gap_upper"]]
            for level in ("i_Q", "ii_Qi"):
                for k, side in enumerate(("lower", "upper")):
                    stops.append(dict(
                        level=level, side=side,
                        reached=bool(row["levels"][level]["at_tolerance"][k]),
                        boxes=row["levels"][level]["boxes"][k],
                        wall_s=row["levels"][level]["wall_s"][k]))
            rows.append(entry)

    def summary(rule):
        sel = [r for r in rows if r["rule"] == rule]
        if not sel:
            return None
        out = dict(endpoints=2 * len(sel), targets=len(sel))
        for key in ("i_Q -> ii_Qi", "ii_Qi -> iii_dual", "iii_dual -> iv_padded"):
            values = [r[key] for r in sel]
            pct = [r[key + " %"] for r in sel]
            out[key] = dict(min=min(values), max=max(values),
                            median=float(np.median(values)),
                            min_pct=min(pct), max_pct=max(pct),
                            median_pct=float(np.median(pct)))
        shares = [r["share_given_up"] for r in sel if r["share_given_up"] is not None]
        out["share_given_up"] = dict(min=min(shares), max=max(shares),
                                     median=float(np.median(shares))) if shares else None
        out["Q_beats_sharp"] = sum(r["Q_beats_sharp"] for r in sel)
        out["shipped_beats_sharp"] = sum(r["shipped_beats_sharp"] for r in sel)
        out["total_width_Q"] = float(np.mean([r["width_Q"] for r in sel]))
        out["total_width_padded"] = float(np.mean([r["width_padded"] for r in sel]))
        out["total_width_sharp"] = float(np.mean([r["width_sharp"] for r in sel]))
        return out

    g = np.array(gaps)
    out = dict(kind="float64",
               selection="c:fi:0 for c in {0, 1, 2} and fi in {0, 1, 2, 3}",
               vectors=len({r["id"].rsplit(":", 1)[0] for r in rows}),
               rows=rows, by_rule={rule: summary(rule) for rule in RULES},
               nesting_violations=violations,
               optimization=dict(
                   tolerance=TOL, endpoints=len(g),
                   max_gap=float(g.max()), median_gap=float(np.median(g)),
                   negative_gaps=int(np.sum(g < -1e-12)),
                   searches=len(stops),
                   stopped_at_tolerance=sum(s["reached"] for s in stops),
                   stopped_on_box_budget=sum(
                       (not s["reached"]) and s["boxes"] >= MAX_BOXES
                       for s in stops),
                   stopped_on_wall_net=sum(
                       (not s["reached"]) and s["boxes"] < MAX_BOXES
                       for s in stops),
                   max_boxes=MAX_BOXES, wall_net_s=BUDGET_S,
                   max_wall_s=max(s["wall_s"] for s in stops) if stops else None,
                   note=("The binding budget is the box count, so the result "
                         "does not depend on machine load; stopped_on_wall_net "
                         "must be 0 for that to hold, and is reported.")))
    K.write_out("relaxation_analysis", out)
    write_table(out)
    print(f"relaxation analysis: {out['vectors']} vectors, {len(rows)} "
          f"(vector, target, calibration) rows")
    print(f"  nesting violations: {len(violations)}")
    o = out["optimization"]
    print(f"  branch-and-bound max gap {o['max_gap']:.2e}, "
          f"negative {o['negative_gaps']}")
    print(f"  searches {o['searches']}: at tolerance {o['stopped_at_tolerance']}, "
          f"on box budget {o['stopped_on_box_budget']}, on wall net "
          f"{o['stopped_on_wall_net']} (max wall {o['max_wall_s']:.1f} s)")
    for rule, s in out["by_rule"].items():
        if s is None:
            continue
        print(f"  {rule}: Q beats sharp {s['Q_beats_sharp']}/{s['targets']}, "
              f"reported interval beats sharp "
              f"{s['shipped_beats_sharp']}/{s['targets']}, "
              f"share of the advantage given up "
              f"{s['share_given_up']['min']:.3f} to {s['share_given_up']['max']:.3f} "
              f"(median {s['share_given_up']['median']:.3f})")
    return out


def write_table(out):
    text = ["# Relaxation breakdown at n = 3", "",
            f"Observation vectors, chosen by rule: {out['selection']}, "
            f"{out['vectors']} vectors, both targets, both endpoints, each with "
            "the plug-in and with the conservative calibration.", "",
            "(i) exact over Q, no pinning; (ii) exact over the product superset "
            "Q_i, target pinned; (iii) the Lagrangian dual with the inner maxima "
            "solved to 1e-10 and no padding; (iv) the implemented padded dual, "
            "that is the region interval as the library reports it.", "",
            f"Branch and bound: tolerance {out['optimization']['tolerance']:.0e}, "
            f"max gap {out['optimization']['max_gap']:.2e} over "
            f"{out['optimization']['endpoints']} endpoint searches, "
            f"{out['optimization']['negative_gaps']} with a certified value "
            f"outside the outer bound. Nesting violations beyond tolerance: "
            f"{len(out['nesting_violations'])}.", ""]
    for rule in RULES:
        s = out["by_rule"].get(rule)
        if s is None:
            continue
        label = f"the {'plug-in' if rule == 'plugin' else 'conservative'} calibration"
        text += [f"## Width expansion with {label}", "",
                 K.md_table(["Step", "Min", "Median", "Max", "Min %", "Median %",
                             "Max %"],
                            [[key, f"{v['min']:.3e}", f"{v['median']:.3e}",
                              f"{v['max']:.3e}", K.fmt(v["min_pct"], 3),
                              K.fmt(v["median_pct"], 3), K.fmt(v["max_pct"], 3)]
                             for key, v in s.items()
                             if key.endswith("iv_padded") or " -> " in key]), "",
                 f"Mean width over the {s['targets']} (vector, target) pairs: "
                 f"Q {s['total_width_Q']:.6f}, reported "
                 f"{s['total_width_padded']:.6f}, "
                 f"sharp Bonferroni {s['total_width_sharp']:.6f}.", "",
                 f"Q is narrower than sharp Bonferroni in "
                 f"{s['Q_beats_sharp']} of {s['targets']} pairs; the reported "
                 f"region interval is narrower in {s['shipped_beats_sharp']} of "
                 f"{s['targets']}.", "",
                 f"Share of the region's attainable advantage over sharp that "
                 f"the three relaxations give up: "
                 f"{s['share_given_up']['min']:.3f} to "
                 f"{s['share_given_up']['max']:.3f}, median "
                 f"{s['share_given_up']['median']:.3f}.", ""]
    if out["nesting_violations"]:
        text += ["## Nesting violations", "",
                 K.md_table(["id", "target", "step", "width expansion"],
                            [[v["id"], v["target"], v["step"],
                              f"{v['width_expansion']:.3e}"]
                             for v in out["nesting_violations"]]), ""]
    path = K.RESULTS / "relaxation_analysis_table.md"
    path.write_text("\n".join(text))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("run", "table"))
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    if args.command == "run":
        do_run(args.workers)
        print("run finished")
        return 0
    do_table()
    return 0


if __name__ == "__main__":
    sys.exit(main())
