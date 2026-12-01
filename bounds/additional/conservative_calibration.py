"""Conservative calibration of the jointly calibrated region on the matched
panel.

Run from the repository root:

    python bounds/additional/conservative_calibration.py calibrate
    python bounds/additional/conservative_calibration.py run   [--workers 10]
    python bounds/additional/conservative_calibration.py table

Two calibrations of the region's scaling kappa are compared. The plug-in
calibration is ``riscpool.region.calibrate``: the empirical 0.95 quantile of
the gauge over m = 2e5 standard normal draws (seed 7). The conservative
calibration uses an order statistic of the same draws.

``calibrate`` computes, for each n in {3, 12, 30}: the smallest k with
P[Bin(m, 0.9501) >= k] <= 1e-4, the k-th smallest gauge value of the shape
(tau, rho) = (0.6, 0.7), the resulting box, the increase over the plug-in
kappa, and the realized source coverage of the plug-in and the conservative
box on 4,000,000 fresh draws from a seed stream disjoint from the calibration
draws and from the panel observations. It writes
``results/conservative_constants.json``, which the other two commands read, so
the constants are fixed before any observation is processed.

``run`` computes the region arm on all 6,000 panel vectors with the
conservative box (run ``conservative_region``). The boxes are read from the
constants file in the parent process before the workers are forked, so no
observation's timing contains any calibration work.

``table`` joins the run with the records of ``baseline_panel.py`` and writes
``results/conservative_calibration.json`` and
``results/conservative_calibration_table.md``.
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
from scipy.stats import binom, chi2, norm

RUN = "conservative_region"
CONSTANTS = "conservative_constants"    # output of ``calibrate``
NS = (3, 12, 30)
# Filled in the parent by ``load_boxes`` before the workers are forked.
CONSERVATIVE_BOX = {}


# ---------------------------------------------------------------------------
# the order statistic
# ---------------------------------------------------------------------------
def smallest_k(m, p, eta):
    """Smallest integer k with P[Bin(m, p) >= k] <= eta, where
    P[X >= k] = binom.sf(k - 1, m, p).

    Independent bisection, written here rather than taken from evalcore, and
    cross-checked against ``core._smallest_binomial_j`` by the caller. The tail
    P[X >= k] is non-increasing in k, so bisection is valid: at k = 0 it is 1
    and at k = m + 1 it is 0.
    """
    lo, hi = 0, m + 1
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if float(binom.sf(mid - 1, m, p)) <= eta:
            hi = mid
        else:
            lo = mid
    return hi


def indexing_checks():
    """Checks of the indexing of ``smallest_k`` that do not depend on the
    panel: a toy case with a closed-form answer, and a direct linear scan."""
    out = {}
    # P[Bin(1, 1/2) >= 0] = 1, >= 1 is 1/2, >= 2 is 0. With eta = 1/4 the
    # answer is therefore exactly 2.
    toy = smallest_k(1, 0.5, 0.25)
    out["toy"] = dict(m=1, p=0.5, eta=0.25, k=int(toy), expected=2,
                      ok=bool(toy == 2),
                      tails=[float(binom.sf(j - 1, 1, 0.5)) for j in (0, 1, 2)])
    # A direct scan at a size where scanning every k is cheap.
    m_small = 2000
    scan = next(j for j in range(m_small + 2)
                if float(binom.sf(j - 1, m_small, K.CAL_P)) <= K.CAL_ETA)
    bisect = smallest_k(m_small, K.CAL_P, K.CAL_ETA)
    out["scan"] = dict(m=m_small, p=K.CAL_P, eta=K.CAL_ETA, scan=int(scan),
                       bisection=int(bisect), ok=bool(scan == bisect))
    # The same bisection as evalcore's, at the real m and at p = 0.95: that is
    # evalcore's 'exact' rule, whose value 190362 evalcore asserts, so the two
    # implementations are compared on a known value.
    mine = smallest_k(core.CAL_M, 0.95, K.CAL_ETA)
    theirs = core._smallest_binomial_j(core.CAL_M, 0.95, K.CAL_ETA)
    out["against_evalcore"] = dict(p=0.95, mine=int(mine), evalcore=int(theirs),
                                    ok=bool(mine == theirs), expected=190362)
    out["all_ok"] = all(v["ok"] for v in out.values() if isinstance(v, dict))
    return out


def gauge_of_draws(draws, n):
    """The region gauge of a matrix of standard normal draws, shape (m, n),
    with the first two columns treated as the targets, exactly as
    ``G.calibrate`` and ``core.gauge_parts`` do.

    The coordinates are i.i.d. N(0, 1), so which two columns carry the targets
    does not change the distribution of the gauge; the panel's targets are 0
    and n - 1 and the calibration's are 0 and 1.
    """
    mT, mO, nr = core.gauge_parts(np.abs(draws), core.CAL_K)
    return core.gauge_values(mT, mO, nr, n), (mT, mO, nr)


def box_of(kappa, n):
    """(z_T, z_O, R) = kappa (tau z0, z0, rho R0), as G.calibrate forms it."""
    z0 = float(norm.isf(core.ALPHA / 2.0))
    R0 = math.sqrt(chi2.ppf(1.0 - core.ALPHA, n))
    return (kappa * core.TAU * z0, kappa * z0, kappa * core.RHO * R0)


def calibrate_n(n):
    """The conservative calibration for one n, next to the plug-in one."""
    m = core.CAL_M
    k = smallest_k(m, K.CAL_P, K.CAL_ETA)
    tail_at_k = float(binom.sf(k - 1, m, K.CAL_P))
    tail_below = float(binom.sf(k - 2, m, K.CAL_P))

    draws = np.abs(np.random.default_rng(core.CAL_SEED).standard_normal((m, n)))
    mT, mO, nr = core.gauge_parts(draws, core.CAL_K)
    del draws
    nu = core.gauge_values(mT, mO, nr, n)
    order = float(np.partition(nu, k - 1)[k - 1])

    kappa = order
    steps = 0
    count = core.count_in_box(mT, mO, nr, box_of(kappa, n))
    while count < k:
        kappa = float(np.nextafter(kappa, np.inf))
        steps += 1
        count = core.count_in_box(mT, mO, nr, box_of(kappa, n))
        if steps > 64:
            raise RuntimeError(f"n={n}: in-sample count stays below k")

    plugin = core.region_rules(n)["plugin"]
    cons_box = box_of(kappa, n)
    return dict(
        n=n, m=m, p=K.CAL_P, eta=K.CAL_ETA,
        k=int(k), k_over_m=k / m,
        tail_at_k=tail_at_k, tail_at_k_minus_1=tail_below,
        order_statistic=order, nextafter_steps=steps, in_sample_count=int(count),
        kappa_plugin=float(plugin["kappa"]), kappa_conservative=float(kappa),
        inflation_pct=100.0 * (kappa / float(plugin["kappa"]) - 1.0),
        box_plugin=[float(v) for v in plugin["box"]],
        box_conservative=[float(v) for v in cons_box],
        zT_plugin=float(plugin["box"][0]), zT_conservative=float(cons_box[0]),
        j_plugin=int(plugin["j"]),
        in_sample_count_plugin=int(plugin["in_sample_count"]),
        kind="float64")


def fresh_coverage(n, boxes):
    """Realized source coverage of each named box on fresh draws: 40 blocks
    of 100,000 from rng(1939, 1, n, block)."""
    counts = {name: 0 for name in boxes}
    total = 0
    for block in range(K.FRESH_BLOCKS):
        g = core.rng(K.STREAM_KEY, K.SUB_FRESH, n, block)
        draws = np.abs(g.standard_normal((K.FRESH_BLOCK_SIZE, n)))
        mT, mO, nr = core.gauge_parts(draws, core.CAL_K)
        del draws
        for name, box in boxes.items():
            counts[name] += core.count_in_box(mT, mO, nr, box)
        total += K.FRESH_BLOCK_SIZE
    out = {"n": n, "draws": total, "blocks": K.FRESH_BLOCKS,
           "seed_stream": f"rng({K.STREAM_KEY}, {K.SUB_FRESH}, {n}, block)",
           "kind": "monte-carlo", "by_box": {}}
    for name, c in counts.items():
        p = c / total
        out["by_box"][name] = dict(
            inside=int(c), coverage=p,
            se=math.sqrt(p * (1.0 - p) / total),
            wilson=K.wilson(c, total))
    return out


def do_calibrate():
    checks = indexing_checks()
    if not checks["all_ok"]:
        raise AssertionError(f"indexing checks failed: {checks}")
    per_n, cover, timing = {}, {}, {}
    for n in NS:
        t0 = time.perf_counter()
        cal = calibrate_n(n)
        timing[str(n)] = dict(calibration_wall_s=time.perf_counter() - t0)
        per_n[str(n)] = cal
        cover[str(n)] = fresh_coverage(
            n, {"plugin": tuple(cal["box_plugin"]),
                "conservative": tuple(cal["box_conservative"])})
    expected_k = 190381              # the value reported in the paper
    k_values = sorted({cal["k"] for cal in per_n.values()})
    out = dict(
        p=K.CAL_P, eta=K.CAL_ETA, m=core.CAL_M, calibration_seed=core.CAL_SEED,
        shape=dict(tau=core.TAU, rho=core.RHO),
        k=k_values, k_expected=expected_k,
        k_matches_expected=bool(k_values == [expected_k]),
        indexing_checks=checks, per_n=per_n, fresh_coverage=cover,
        calibration_cost=timing,
        note=("k does not depend on n: it is a property of the binomial tail "
              "alone. kappa and the box do depend on n through the gauge."),
        guarantee=(
            "Let F(kappa) be the true source coverage of the box at multiplier "
            "kappa. The k-th smallest of m = 200000 i.i.d. gauge values is used, "
            "and k is the smallest integer with P[Bin(m, 0.9501) >= k] <= 1e-4. "
            "If F(kappa_conservative) < 0.9501 then the in-sample count at "
            "kappa_conservative, "
            "which is at least k by construction, would be a Bin(m, F) draw of "
            "at least k with probability at most 1e-4. Hence "
            "P[F(kappa_conservative) >= 0.9501] >= 1 - 1e-4. Conditional on that "
            "calibration event the source coverage is at least 0.9501, and the "
            "response coverage of the region interval is at least 0.9501, or "
            "0.9501 - alpha_C with an anchor. Unconditionally the response "
            "coverage is at least (1 - 1e-4) 0.9501 >= 0.9501 - 1e-4 = 0.9500. "
            "One shape is used throughout, so no multiplicity "
            "correction across shapes arises. This is a statement in real "
            "arithmetic; the float64 evaluation of the gauge and of the box is "
            "reported separately."),
        kind="guarantee plus float64 plus monte-carlo, labelled per field")
    K.write_out(CONSTANTS, out)
    return out


# ---------------------------------------------------------------------------
# the panel run
# ---------------------------------------------------------------------------
def load_boxes():
    """Read the constants written by ``calibrate`` into ``CONSERVATIVE_BOX``.
    Called in the parent before any worker is forked, so a worker never
    calibrates."""
    cal = core.read_json(K.out_json(CONSTANTS))
    CONSERVATIVE_BOX.clear()
    for key, value in cal["per_n"].items():
        CONSERVATIVE_BOX[int(key)] = tuple(float(v)
                                           for v in value["box_conservative"])
    missing = [n for n in NS if n not in CONSERVATIVE_BOX]
    if missing:
        raise RuntimeError(f"constants file has no box for n in {missing}")
    core.warm_caches()
    return CONSERVATIVE_BOX


def work_region(args):
    """The region arm with the conservative box on one panel vector."""
    cell, fi, rep = args
    sysd = core.system(cell, fi)
    if sysd["n"] not in CONSERVATIVE_BOX:
        raise RuntimeError("the conservative box was not loaded in the parent process")
    box = CONSERVATIVE_BOX[sysd["n"]]
    z = core.observation(cell, fi, rep, core.KEY_PANEL)
    ab = sysd["ab"]
    report, wall, cpu = core.timed(lambda: core.arm_region(z, sysd, ab, box))
    scored = core.score("region_conservative", report, sysd["truth"], wall, cpu)
    scored["box"] = [float(v) for v in box]
    e_true = core.true_error(sysd, z)
    return dict(id=core.vector_id(cell, fi, rep), cell=cell, fixture=fi,
                replicate=rep, n=sysd["n"], sigma=sysd["sigma"],
                noise_key=core.KEY_PANEL, targets=list(sysd["ids"]),
                truth=[float(v) for v in sysd["truth"]],
                arm_order=["region_conservative"],
                arms={"region_conservative": scored},
                source=dict(in_region_conservative=core.in_region(
                    e_true, sysd["ids"], box)),
                elapsed_s=scored["elapsed_s"], cpu_s=scored["cpu_s"])


def panel_items():
    return [(core.vector_id(c, fi, rep), (c, fi, rep))
            for c in K.CELLS for fi in K.FIXTURES for rep in K.REPS]


def do_run(workers):
    cal = core.read_json(K.out_json(CONSTANTS))
    core.run_records(
        RUN, panel_items(), work_region, workers,
        extra_manifest=K.run_extra(
            "conservative_calibration", stage="region",
            boxes={str(n): cal["per_n"][str(n)]["box_conservative"] for n in NS},
            input_files=[str(K.out_json(CONSTANTS))]),
        warmup=load_boxes)


# ---------------------------------------------------------------------------
# the table
# ---------------------------------------------------------------------------
def do_table():
    import baseline_panel as S
    cal = core.read_json(K.out_json(CONSTANTS))
    base = core.load_records(S.PANEL)
    cons = core.load_records(RUN)

    arms = {arm: K.summarize_arm(base, arm) for arm in S.ARMS}
    arms["region_conservative"] = K.summarize_arm(cons, "region_conservative")

    keys = ["0", "1", "2", "3", "4", "5", "pooled"]

    def block(arm, key):
        return (arms[arm]["pooled"] if key == "pooled"
                else arms[arm]["by_cell"][key])

    width_rows, decision_rows = [], []
    for key in keys:
        c, s = block("conservative", key)["mean_width"], block("sharp", key)["mean_width"]
        r_plugin = block("region", key)["mean_width"]
        r_cons = block("region_conservative", key)["mean_width"]
        width_rows.append(dict(
            cell=key, conservative=c, sharp=s,
            region_plugin=r_plugin, region_conservative=r_cons,
            gain_region_plugin_vs_sharp=K.gain(s, r_plugin),
            gain_region_conservative_vs_sharp=K.gain(s, r_cons),
            gain_region_plugin_vs_conservative=K.gain(c, r_plugin),
            gain_region_conservative_vs_conservative=K.gain(c, r_cons),
            width_cost_pct=K.gain(r_plugin, r_cons)))
        for arm in ("region", "region_conservative"):
            b = block(arm, key)
            decision_rows.append(dict(
                cell=key, arm=arm, coverage=b["coverage"],
                coverage_wilson=b["coverage_wilson"],
                joint_covered=b["joint_covered"], n_vectors=b["n_vectors"],
                opportunities=b["opportunities"], determinate=b["determinate"],
                determinate_pct=b["determinate_pct"], false=b["false"],
                abstain=b["abstain"], mean_elapsed_s=b["mean_elapsed_s"]))

    transfer = K.decision_transfer(
        [*base], "sharp", "region")
    # The conservative-calibration arm lives in another run, so the transfer
    # is computed on a merged view of the two runs rather than across runs.
    merged = []
    index_cons = {r["id"]: r for r in cons}
    for rec in base:
        if rec.get("status") != "OK" or rec["id"] not in index_cons:
            continue
        other = index_cons[rec["id"]]
        if other.get("status") != "OK":
            continue
        merged.append(dict(rec, arms=dict(
            rec["arms"],
            region_conservative=other["arms"]["region_conservative"])))
    transfer_cons = K.decision_transfer(merged, "sharp", "region_conservative")
    transfer_between = K.decision_transfer(merged, "region", "region_conservative")

    ids, cell, fixture, w_sharp, w_cons = K.paired_widths(
        merged, "sharp", "region_conservative")
    boot_cons = K.bootstrap_diff(cell, fixture, w_sharp, w_cons)
    _, cell_o, fixture_o, w_sharp_o, w_plugin = K.paired_widths(merged, "sharp", "region")
    boot_plugin = K.bootstrap_diff(cell_o, fixture_o, w_sharp_o, w_plugin)

    source_cons = sum(1 for r in cons if r.get("status") == "OK"
                      and r["source"]["in_region_conservative"])
    source_plugin = sum(1 for r in base if r.get("status") == "OK"
                        and r["source"]["in_region"])
    n_ok = sum(1 for r in cons if r.get("status") == "OK")

    out = dict(
        kind="float64",
        calibration=cal, widths=width_rows, decisions=decision_rows,
        # values printed in the paper for the plug-in calibration
        paper_plugin=dict(gain_region_vs_sharp_pooled=8.92,
                          gain_region_vs_conservative_pooled=13.38,
                          region_pooled_width=0.2339),
        transfer_sharp_to_region_plugin=transfer,
        transfer_sharp_to_region_conservative=transfer_cons,
        transfer_region_plugin_to_conservative=transfer_between,
        paired_width_sharp_to_region_plugin=boot_plugin,
        paired_width_sharp_to_region_conservative=boot_cons,
        source_coverage_on_the_panel=dict(
            vectors=n_ok, region_plugin=source_plugin,
            region_conservative=source_cons,
            region_plugin_rate=source_plugin / n_ok if n_ok else None,
            region_conservative_rate=source_cons / n_ok if n_ok else None,
            note=("Realized source coverage on the 6,000 panel vectors, which "
                  "are 30 independent error vectors per system reused across "
                  "cells; this is not an independent 6,000-draw sample and is "
                  "reported next to the 4,000,000 fresh draws, not instead of "
                  "them.")),
        runtime_note=(
            "The region constants are computed once by the calibrate step and "
            "read from its output file before any observation is processed, so "
            "no observation's timing contains calibration work. The one-off "
            "calibration cost is in calibration.calibration_cost."),
        arms=arms)
    K.write_out("conservative_calibration", out)
    write_table(out)
    return out


def write_table(out):
    cal = out["calibration"]
    text = ["# Conservative calibration of the region, matched panel", "",
            f"p = {cal['p']}, eta = {cal['eta']}, m = {cal['m']}, "
            f"calibration seed {cal['calibration_seed']}, shape "
            f"(tau, rho) = ({cal['shape']['tau']}, {cal['shape']['rho']}).", "",
            f"k = {cal['k'][0]} for every n "
            f"(expected {cal['k_expected']}: "
            f"{'matches' if cal['k_matches_expected'] else 'DOES NOT MATCH'}), "
            f"k/m = {cal['per_n']['3']['k_over_m']:.6f}.", "",
            "## Calibration per n (float64)", ""]
    rows = []
    for n in NS:
        c = cal["per_n"][str(n)]
        f = cal["fresh_coverage"][str(n)]["by_box"]
        rows.append([n, c["k"], K.fmt(c["k_over_m"], 6), K.fmt(c["kappa_plugin"], 6),
                     K.fmt(c["kappa_conservative"], 6), K.fmt(c["inflation_pct"], 3),
                     K.fmt(c["zT_plugin"], 4), K.fmt(c["zT_conservative"], 4),
                     f"{f['plugin']['coverage']:.6f} ({f['plugin']['se']:.2e})",
                     f"{f['conservative']['coverage']:.6f} "
                     f"({f['conservative']['se']:.2e})"])
    text.append(K.md_table(
        ["n", "k", "k/m", "plug-in kappa", "conservative kappa", "increase %",
         "plug-in z_T", "conservative z_T", "plug-in coverage (SE)",
         "conservative coverage (SE)"], rows))
    text += ["", "Source coverage is on 4,000,000 fresh draws per n, "
             "40 blocks of 100,000, from a stream disjoint from the "
             "calibration seed and from the panel observations.", "",
             "## Mean width on the 6,000 panel vectors", ""]
    text.append(K.md_table(
        ["Cell", "C", "S", "R (plug-in)", "R (conservative)",
         "R plug-in vs S %", "R conservative vs S %", "R plug-in vs C %",
         "R conservative vs C %", "width cost of the conservative calibration %"],
        [[r["cell"], K.fmt(r["conservative"], 4), K.fmt(r["sharp"], 4),
          K.fmt(r["region_plugin"], 4), K.fmt(r["region_conservative"], 4),
          K.fmt(r["gain_region_plugin_vs_sharp"], 2),
          K.fmt(r["gain_region_conservative_vs_sharp"], 2),
          K.fmt(r["gain_region_plugin_vs_conservative"], 2),
          K.fmt(r["gain_region_conservative_vs_conservative"], 2),
          K.fmt(-(r["width_cost_pct"] or 0.0), 3)] for r in out["widths"]]))
    text += ["", "## Coverage and decisions", ""]
    text.append(K.md_table(
        ["Cell", "Arm", "Joint coverage", "Wilson", "Determinate %", "False",
         "Abstain", "Mean wall s"],
        [[r["cell"], r["arm"], K.fmt(r["coverage"], 4),
          f"[{r['coverage_wilson'][0]:.4f}, {r['coverage_wilson'][1]:.4f}]",
          K.fmt(r["determinate_pct"], 2), r["false"], r["abstain"],
          K.fmt(r["mean_elapsed_s"], 4)] for r in out["decisions"]]))
    text += ["", "## Guarantee (real arithmetic)", "", cal["guarantee"], "",
             out["runtime_note"], ""]
    path = K.RESULTS / "conservative_calibration_table.md"
    path.write_text("\n".join(text))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("calibrate", "run", "table"))
    ap.add_argument("--workers", type=int, default=10)
    args = ap.parse_args()
    if args.command == "calibrate":
        out = do_calibrate()
        print(f"k = {out['k']} (expected {out['k_expected']}, "
              f"matches {out['k_matches_expected']})")
        for n in NS:
            c = out["per_n"][str(n)]
            f = out["fresh_coverage"][str(n)]["by_box"]
            print(f"  n={n:2d}  kappa {c['kappa_plugin']:.6f} -> "
                  f"{c['kappa_conservative']:.6f} "
                  f"(+{c['inflation_pct']:.3f}%)  zT {c['zT_plugin']:.4f} -> "
                  f"{c['zT_conservative']:.4f}  coverage "
                  f"{f['plugin']['coverage']:.6f} -> "
                  f"{f['conservative']['coverage']:.6f}")
        return 0
    if args.command == "run":
        do_run(args.workers)
        print("run finished")
        return 0
    out = do_table()
    pooled = out["widths"][-1]
    print(f"pooled width: C {pooled['conservative']:.4f}  S {pooled['sharp']:.4f}  "
          f"R plug-in {pooled['region_plugin']:.4f}  "
          f"R conservative {pooled['region_conservative']:.4f}")
    print(f"pooled gain vs sharp: plug-in "
          f"{pooled['gain_region_plugin_vs_sharp']:.2f}%  conservative "
          f"{pooled['gain_region_conservative_vs_sharp']:.2f}%  "
          f"(paper, plug-in: 8.92%)")
    print(f"pooled gain vs conservative propagation: plug-in "
          f"{pooled['gain_region_plugin_vs_conservative']:.2f}%  conservative "
          f"{pooled['gain_region_conservative_vs_conservative']:.2f}%  "
          f"(paper, plug-in: 13.38%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
