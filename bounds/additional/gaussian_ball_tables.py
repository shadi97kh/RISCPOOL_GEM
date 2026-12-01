"""Summary tables for the Gaussian ball and the exact independent rectangle.

Run from the repository root:

    python bounds/additional/gaussian_ball_tables.py

Joins the four runs of ``gaussian_ball.py`` with the baseline panel records
(``baseline_panel.py``) and the region with conservative calibration
(``conservative_calibration.py``), and writes ``results/gaussian_ball.json``
and ``results/gaussian_ball_table.md``. Computes nothing new about a method:
every width, coverage and decision comes from the records.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import analysis_common as K
import evalcore as core

import json
import math

import numpy as np

import baseline_panel as S
import conservative_calibration as A
import gaussian_ball as B


def merge(runs, cells):
    """One record per id, carrying the arms of every run that has it.

    ``runs`` maps a run name to the list of arm names to take from it. A record
    missing from a run, or not OK in it, drops the whole id and is reported.
    """
    loaded = {name: {r["id"]: r for r in core.load_records(name)}
              for name in runs}
    first = next(iter(runs))
    out, dropped = [], []
    for rid, rec in loaded[first].items():
        if rec.get("status") != "OK" or rec["cell"] not in cells:
            if rec["cell"] in cells:
                dropped.append(rid)
            continue
        arms, ok = {}, True
        for name, wanted in runs.items():
            other = loaded[name].get(rid)
            if other is None or other.get("status") != "OK":
                ok = False
                break
            for arm in wanted:
                if arm not in other["arms"]:
                    ok = False
                    break
                arms[arm] = other["arms"][arm]
        if not ok:
            dropped.append(rid)
            continue
        out.append(dict(rec, arms=arms))
    out.sort(key=lambda r: (r["cell"], r["fixture"], r["replicate"]))
    return out, dropped


def comparison(records, arms, cells, reference="sharp"):
    """Width, coverage, decisions, runtime and the paired difference to
    ``reference`` for each arm, per cell and pooled."""
    summaries = {arm: K.summarize_arm(records, arm, cells=cells) for arm in arms}
    keys = [str(c) for c in cells] + ["pooled"]

    def block(arm, key):
        return (summaries[arm]["pooled"] if key == "pooled"
                else summaries[arm]["by_cell"][key])

    rows = []
    for key in keys:
        ref = block(reference, key)
        for arm in arms:
            b = block(arm, key)
            if b is None:
                continue
            row = dict(cell=key, arm=arm, n_vectors=b["n_vectors"],
                       mean_width=b["mean_width"],
                       coverage=b["coverage"], coverage_wilson=b["coverage_wilson"],
                       joint_covered=b["joint_covered"],
                       determinate=b["determinate"],
                       determinate_pct=b["determinate_pct"],
                       false=b["false"], abstain=b["abstain"],
                       mean_elapsed_s=b["mean_elapsed_s"],
                       gain_vs_reference=K.gain(ref["mean_width"], b["mean_width"]))
            rows.append(row)
    paired, transfers = {}, {}
    for arm in arms:
        if arm == reference:
            continue
        ids, cell, fixture, wr, wa = K.paired_widths(records, reference, arm,
                                                     cells=cells)
        if len(ids):
            paired[arm] = K.bootstrap_diff(cell, fixture, wr, wa)
        transfers[arm] = K.decision_transfer(records, reference, arm, cells=cells)
    return dict(rows=rows, paired_vs_reference=paired,
                decision_transfer_vs_reference=transfers,
                reference=reference, summaries=summaries)


def gap_report(records):
    """Optimization gap of the n = 3 branch and bound, over all endpoints."""
    gaps, reached, boxes, unresolved, failures = [], 0, [], 0, 0
    total = 0
    per_cell = {}
    for rec in records:
        for target, sides in rec["endpoints"].items():
            for side, bb in sides.items():
                total += 1
                gaps.append(bb["gap"])
                reached += bool(bb["reached_tolerance"])
                boxes.append(bb["evaluated"])
                unresolved += bb["unresolved_boxes"]
                failures += bb["numerical_failure"] + bb["infeasible"]
                slot = per_cell.setdefault(str(rec["cell"]),
                                           dict(endpoints=0, at_tolerance=0, gaps=[]))
                slot["endpoints"] += 1
                slot["at_tolerance"] += bool(bb["reached_tolerance"])
                slot["gaps"].append(bb["gap"])
    for slot in per_cell.values():
        g = np.array(slot.pop("gaps"))
        slot.update(max_gap=float(g.max()), median_gap=float(np.median(g)),
                    mean_gap=float(g.mean()))
    g = np.array(gaps)
    negative = int(np.sum(g < -1e-12))
    return dict(endpoints=total, at_tolerance=reached,
                at_tolerance_pct=100.0 * reached / total if total else None,
                tolerance=B.TOL_N3, max_gap=float(g.max()),
                median_gap=float(np.median(g)), mean_gap=float(g.mean()),
                p99_gap=float(np.quantile(g, 0.99)),
                negative_gaps=negative,
                mean_boxes=float(np.mean(boxes)), max_boxes=int(np.max(boxes)),
                unresolved_boxes=unresolved, box_failures=failures,
                per_cell=per_cell,
                note=("A negative gap would mean a certified-feasible value "
                      "outside the outer bound, that is a defect; the count is "
                      "reported rather than assumed to be zero."))


def ball_runtime(records):
    """Wall seconds per observation vector spent on the n = 3 ball bracket.

    The ball arms are not timed by ``core.score`` (they are not a single library
    call), so the per-vector cost is rebuilt from what the records do store:
    the dense grid's wall time plus the wall time of the four endpoint
    searches. This is the cost of bracketing the exact projection, not of a
    method meant for routine use.
    """
    per_cell = {}
    for rec in records:
        total = rec["grid_wall_s"]
        for sides in rec["endpoints"].values():
            for bb in sides.values():
                total += bb["wall_s"]
        per_cell.setdefault(str(rec["cell"]), []).append(total)
    out = {}
    pooled = []
    for key, values in per_cell.items():
        pooled += values
        out[key] = dict(vectors=len(values), mean_wall_s=float(np.mean(values)),
                        median_wall_s=float(np.median(values)),
                        max_wall_s=float(np.max(values)))
    out["pooled"] = dict(vectors=len(pooled), mean_wall_s=float(np.mean(pooled)),
                         median_wall_s=float(np.median(pooled)),
                         max_wall_s=float(np.max(pooled)))
    out["note"] = ("Measured under 10 concurrent workers, so it is an upper "
                   "bound on the single-process cost per vector.")
    return out


def verdict_shares(records):
    """Shares of (vector, target) pairs on which the ball is provably wider
    than the sharp rectangle, provably narrower, or undecided."""
    per_cell = {}
    for rec in records:
        slot = per_cell.setdefault(str(rec["cell"]),
                                   dict(pairs=0, wider=0, narrower=0, undecided=0,
                                        by_target={}))
        for target, row in rec["verdicts"].items():
            slot["pairs"] += 1
            key = {"ball provably wider": "wider",
                   "ball provably narrower": "narrower",
                   "undecided": "undecided"}[row["verdict"]]
            slot[key] += 1
            t = slot["by_target"].setdefault(target, dict(pairs=0, wider=0,
                                                          narrower=0, undecided=0))
            t["pairs"] += 1
            t[key] += 1
    pooled = dict(pairs=0, wider=0, narrower=0, undecided=0)
    for slot in per_cell.values():
        for key in pooled:
            pooled[key] += slot[key]
    for slot in list(per_cell.values()) + [pooled]:
        if slot["pairs"]:
            slot["wider_pct"] = 100.0 * slot["wider"] / slot["pairs"]
            slot["narrower_pct"] = 100.0 * slot["narrower"] / slot["pairs"]
            slot["undecided_pct"] = 100.0 * slot["undecided"] / slot["pairs"]
    return dict(per_cell=per_cell, pooled=pooled)


def main():
    baseline_arms = ["conservative", "sharp", "region", "profile"]

    # n = 3. Baseline arms come from the baseline panel and the region with
    # conservative calibration; the ball and the independent rectangle from
    # the n = 3 run.
    n3_records, n3_dropped = merge(
        {B.RUN_OF["n3"]: ["ball_inner", "ball_outer_bb", "rect_indep"],
         S.PANEL: baseline_arms,
         A.RUN: ["region_conservative"]}, B.N3_CELLS)
    n3_arms = ["conservative", "sharp", "region", "region_conservative", "profile",
               "rect_indep", "ball_outer_bb", "ball_inner"]
    n3 = comparison(n3_records, n3_arms, B.N3_CELLS)
    n3["gap"] = gap_report(n3_records)
    n3["ball_runtime"] = ball_runtime(n3_records)
    n3["dropped_ids"] = n3_dropped

    # The independent rectangle on all six cells.
    rect_records, rect_dropped = merge(
        {B.RUN_OF["rectangle"]: ["rect_indep"],
         S.PANEL: baseline_arms,
         A.RUN: ["region_conservative"]}, K.CELLS)
    rectangle = comparison(rect_records, ["conservative", "sharp", "region",
                                          "region_conservative", "profile",
                                          "rect_indep"], K.CELLS)
    rectangle["dropped_ids"] = rect_dropped
    rectangle["z_per_n"] = {str(n): B.indep_z(n) for n in (3, 12, 30)}
    rectangle["bonferroni_z_per_n"] = {
        str(n): float(core.norm.isf(core.ALPHA / (2 * n))) for n in (3, 12, 30)}

    # n = 12 and 30.
    large_records, large_dropped = merge(
        {B.RUN_OF["large_n"]: ["ball_inner", "ball_outer_region", "sharp",
                               "rect_indep"],
         S.PANEL: ["conservative", "region", "profile"],
         A.RUN: ["region_conservative"]}, B.LARGE_N_CELLS)
    large_n = comparison(large_records,
                         ["conservative", "sharp", "region", "region_conservative",
                          "profile", "rect_indep", "ball_outer_region",
                          "ball_inner"], B.LARGE_N_CELLS)
    large_n["verdicts"] = verdict_shares(large_records)
    large_n["dropped_ids"] = large_dropped

    # Cell 4 at the fixed scale.
    fixed_records = [r for r in core.load_records(B.RUN_OF["fixed_scale"])
                     if r.get("status") == "OK"]
    fixed_scale = comparison(fixed_records,
                             ["sharp", "region", "profile", "rect_indep",
                              "ball_outer_region", "ball_inner"], (4,))
    fixed_scale["verdicts"] = verdict_shares(fixed_records)
    # values printed in the paper for the fixed-scale test
    fixed_scale["paper"] = dict(profile_coverage=0.933, sharp_coverage=1.000,
                                region_coverage=0.999, profile_false=9,
                                sharp_false=0, region_false=1)

    out = dict(kind="float64",
               ball=dict(cutoff={str(n): float(core.ball_cutoff(n)) for n in (3, 12, 30)},
                         radius={str(n): float(core.R_ball(n)) for n in (3, 12, 30)},
                         source_coverage="0.95 exactly, by construction, no calibration"),
               n3=n3, rectangle=rectangle, large_n=large_n, fixed_scale=fixed_scale)
    K.write_out("gaussian_ball", out)
    write_table(out)

    g = n3["gap"]
    print(f"n = 3 gap: {g['at_tolerance']}/{g['endpoints']} endpoints at "
          f"{g['tolerance']:.0e}, max {g['max_gap']:.2e}, median "
          f"{g['median_gap']:.2e}, negative {g['negative_gaps']}")
    for name, block in (("n = 3", n3), ("n = 12 and 30", large_n)):
        pooled = [r for r in block["rows"] if r["cell"] == "pooled"]
        print(f"{name} pooled mean width:")
        for r in pooled:
            print(f"   {r['arm']:20s} {r['mean_width']:.4f}  coverage "
                  f"{r['coverage']:.4f}  vs sharp {r['gain_vs_reference']:+.2f}%"
                  if r["gain_vs_reference"] is not None else
                  f"   {r['arm']:20s} {r['mean_width']:.4f}")
    v = large_n["verdicts"]["pooled"]
    print(f"n = 12 and 30 verdicts pooled: wider {v['wider']}/{v['pairs']} "
          f"({v['wider_pct']:.1f}%), narrower {v['narrower']} "
          f"({v['narrower_pct']:.1f}%), undecided {v['undecided']} "
          f"({v['undecided_pct']:.1f}%)")
    return 0


def width_table(block, title, arms):
    keys = sorted({r["cell"] for r in block["rows"]},
                  key=lambda k: (k == "pooled", k))
    rows = []
    for key in keys:
        by_arm = {r["arm"]: r for r in block["rows"] if r["cell"] == key}
        rows.append([key] + [K.fmt(by_arm[a]["mean_width"], 4) if a in by_arm else "n/a"
                             for a in arms])
    return [f"### {title}", "", K.md_table(["Cell"] + arms, rows), ""]


def coverage_table(block, arms):
    keys = sorted({r["cell"] for r in block["rows"]},
                  key=lambda k: (k == "pooled", k))
    rows = []
    for key in keys:
        for r in block["rows"]:
            if r["cell"] != key or r["arm"] not in arms:
                continue
            rows.append([key, r["arm"], r["n_vectors"], K.fmt(r["coverage"], 4),
                         f"[{r['coverage_wilson'][0]:.4f}, {r['coverage_wilson'][1]:.4f}]",
                         K.fmt(r["determinate_pct"], 2), r["false"], r["abstain"],
                         K.fmt(r["gain_vs_reference"], 2),
                         K.fmt(r["mean_elapsed_s"], 4)])
    return [K.md_table(["Cell", "Arm", "Vectors", "Joint coverage", "Wilson",
                        "Determinate %", "False", "Abstain", "vs sharp %",
                        "Mean wall s"], rows), ""]


def write_table(out):
    text = ["# The full Gaussian ball at the matched simultaneous level", "",
            "Ball: ||e||_2^2 <= chi2_n^{-1}(0.95), radius "
            + ", ".join(f"{out['ball']['radius'][str(n)]:.4f} at n = {n}"
                        for n in (3, 12, 30))
            + ". Source coverage 0.95 exactly, no calibration.", ""]

    n3, rect = out["n3"], out["rectangle"]
    large, fixed = out["large_n"], out["fixed_scale"]
    arms1 = ["conservative", "sharp", "region", "region_conservative", "profile",
             "rect_indep", "ball_inner", "ball_outer_bb"]
    text += ["## n = 3 (cells 0 to 2, 3,000 vectors), bracket of the exact projection", ""]
    g = n3["gap"]
    text += [f"Branch and bound: {g['at_tolerance']} of {g['endpoints']} endpoints "
             f"reached the {g['tolerance']:.0e} tolerance; max gap "
             f"{g['max_gap']:.2e}, median {g['median_gap']:.2e}, 99th percentile "
             f"{g['p99_gap']:.2e}; mean {g['mean_boxes']:.0f} boxes per endpoint; "
             f"{g['negative_gaps']} endpoints with a certified value outside the "
             f"outer bound; {g['unresolved_boxes']} unresolved boxes and "
             f"{g['box_failures']} box failures.", "",
             "The ball row to compare against the other methods is `ball_outer_bb`, "
             "the valid outer bracket; `ball_inner` is the certified-feasible "
             "inner bracket and is NOT a valid interval, it is the lower end of "
             "the bracket on the exact projection.", ""]
    text += width_table(n3, "Mean width", arms1)
    text += coverage_table(n3, arms1)
    text += ["Paired width difference against the sharp Bonferroni rectangle, "
             "95% interval from 10,000 resamples of whole vectors within "
             "fixtures:", "",
             K.md_table(["Arm", "Mean difference", "95% interval"],
                        [[arm, f"{v['mean']:+.6f}",
                          f"[{v['ci95'][0]:+.6f}, {v['ci95'][1]:+.6f}]"]
                         for arm, v in n3["paired_vs_reference"].items()]), "",
             "Threshold opportunities against sharp (36,000 would be the full "
             "panel; here 18,000 for three cells):", "",
             K.md_table(["Arm", "Opportunities", "Gained", "Gained incorrect",
                         "Lost", "Reversed"],
                        [[arm, v["opportunities"], v["gained"],
                          v["gained_incorrect"], v["lost"], v["reversed"]]
                         for arm, v in n3["decision_transfer_vs_reference"].items()]),
             ""]

    rt = n3["ball_runtime"]
    text += ["Cost of bracketing the exact ball projection, wall seconds per "
             "observation vector under 10 workers (grid plus the four endpoint "
             "searches):", "",
             K.md_table(["Cell", "Vectors", "Mean", "Median", "Max"],
                        [[key, rt[key]["vectors"], K.fmt(rt[key]["mean_wall_s"], 3),
                          K.fmt(rt[key]["median_wall_s"], 3),
                          K.fmt(rt[key]["max_wall_s"], 3)]
                         for key in sorted(rt, key=lambda k: (k == "pooled", k))
                         if key != "note"]), "",
             rt["note"], ""]

    text += ["## The exact independent rectangle, all 6,000 vectors", "",
             "z = Phi^{-1}((1 + 0.95^(1/n))/2) = "
             + ", ".join(f"{rect['z_per_n'][str(n)]:.6f} at n = {n}"
                         for n in (3, 12, 30))
             + ", against the Bonferroni "
             + ", ".join(f"{rect['bonferroni_z_per_n'][str(n)]:.6f}"
                         for n in (3, 12, 30)) + ".", ""]
    arms2 = ["conservative", "sharp", "region", "region_conservative", "profile",
             "rect_indep"]
    text += width_table(rect, "Mean width", arms2)
    text += coverage_table(rect, ["sharp", "rect_indep"])

    text += ["## n = 12 and 30 (cells 3 to 5, 3,000 vectors), bounds from both sides",
             ""]
    v = large["verdicts"]
    rows = []
    for key in sorted(v["per_cell"]):
        slot = v["per_cell"][key]
        rows.append([key, slot["pairs"], slot["wider"], K.fmt(slot["wider_pct"], 1),
                     slot["narrower"], K.fmt(slot["narrower_pct"], 1),
                     slot["undecided"], K.fmt(slot["undecided_pct"], 1)])
    slot = v["pooled"]
    rows.append(["pooled", slot["pairs"], slot["wider"], K.fmt(slot["wider_pct"], 1),
                 slot["narrower"], K.fmt(slot["narrower_pct"], 1),
                 slot["undecided"], K.fmt(slot["undecided_pct"], 1)])
    text += [K.md_table(["Cell", "(vector, target) pairs", "Ball provably wider",
                         "%", "Ball provably narrower", "%", "Undecided", "%"],
                        rows), ""]
    arms3 = ["conservative", "sharp", "region", "region_conservative", "profile",
             "rect_indep", "ball_inner", "ball_outer_region"]
    text += width_table(large, "Mean width", arms3)
    text += coverage_table(large, arms3)

    text += ["## Cell 4 at the fixed scale a/S = 0.1", ""]
    arms4 = ["sharp", "region", "profile", "rect_indep", "ball_inner",
             "ball_outer_region"]
    text += width_table(fixed, "Mean width", arms4)
    text += coverage_table(fixed, arms4)
    paper = fixed["paper"]
    text += [f"The values printed in the paper for the same 1,000 vectors are "
             f"profile {paper['profile_coverage']}, sharp "
             f"{paper['sharp_coverage']} and region "
             f"{paper['region_coverage']} coverage with "
             f"{paper['profile_false']}, {paper['sharp_false']} and "
             f"{paper['region_false']} false decisions of 6,000.", ""]
    path = K.RESULTS / "gaussian_ball_table.md"
    path.write_text("\n".join(text))
    return path


if __name__ == "__main__":
    sys.exit(main())
