"""Baseline methods on the matched panel.

Run from the repository root:

    python bounds/additional/baseline_panel.py run     [--workers 10]
    python bounds/additional/baseline_panel.py timing  [--vectors 600]
    python bounds/additional/baseline_panel.py check

``run`` recomputes conservative propagation, sharp Bonferroni bounds, the
jointly calibrated region with the plug-in constants and the local profile with
cutoff chi2_1(.975) on the 6,000 panel vectors (run ``baseline_panel``), and
the same four arms on the 1,000 cell-4 vectors at the fixed scale a/S = 0.1
(run ``baseline_fixed_scale``).

``timing`` repeats the four arms in a single process with no workers on a fixed
subset (replicates 0 to 19 of every cell and fixture by default) and writes
``results/baseline_timing.json``. It is the only pass comparable with the
per-observation seconds quoted in the paper; the times stored by ``run`` are
measured inside concurrent workers.

``check`` rebuilds the panel statistics from the records, compares them with
the values printed in the paper at the printed precision and writes
``results/baseline.json`` and ``results/baseline_table.md``. It exits 0 when
every value agrees and 3 otherwise.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import analysis_common as K      # imports evalcore, so it precedes numpy
import evalcore as core

import argparse
import json

import numpy as np

PANEL = "baseline_panel"
FIXED = "baseline_fixed_scale"
ARMS = ("conservative", "sharp", "region", "profile")
FIXED_SCALE = [0.1, 0.1]

# Values printed in the paper for the matched panel: mean widths per cell and
# pooled, percent gains of the region over sharp (RVS) and over conservative
# propagation (RVC) and of sharp over conservative propagation (SVC), and mean
# seconds per observation. The region values are those of the plug-in
# calibration. Transcribed; nothing here is computed.
PAPER_WIDTH = {
    "0": dict(conservative=.1036, sharp=.1030, region=.1017, profile=.1010),
    "1": dict(conservative=.1834, sharp=.1818, region=.1763, profile=.1732),
    "2": dict(conservative=.1569, sharp=.1569, region=.1539, profile=.1509),
    "3": dict(conservative=.2095, sharp=.2067, region=.1908, profile=.1746),
    "4": dict(conservative=.4467, sharp=.4386, region=.3839, profile=.3253),
    "5": dict(conservative=.5204, sharp=.4541, region=.3972, profile=.3459),
    "pooled": dict(conservative=.2701, sharp=.2569, region=.2339, profile=.2118),
}
PAPER_RVS = {"0": 1.32, "1": 3.03, "2": 1.91, "3": 7.71, "4": 12.48, "5": 12.54,
             "pooled": 8.92}
PAPER_RVC = {"0": 1.91, "1": 3.91, "2": 1.91, "3": 8.93, "4": 14.06, "5": 23.67,
             "pooled": 13.38}
PAPER_SVC = {"0": 0.60, "1": 0.90, "2": 0.00, "3": 1.32, "4": 1.80, "5": 12.73,
             "pooled": 4.90}
PAPER_RUNTIME = dict(sharp=0.004, region=0.099, profile=0.059)


# ---------------------------------------------------------------------------
# the run
# ---------------------------------------------------------------------------
def one_vector(cell, fi, rep, scale=None):
    """All four arms on one panel vector. ``scale`` None is the cell's own a/S
    interval; ``[0.1, 0.1]`` is the fixed-scale test."""
    sysd = core.system(cell, fi)
    z = core.observation(cell, fi, rep, core.KEY_PANEL)
    ab = sysd["ab"] if scale is None else core.scaled_ab(sysd, scale)
    box = core.region_rules(sysd["n"])["plugin"]["box"]
    truth = sysd["truth"]

    arms = {}
    report, wall, cpu = core.timed(lambda: core.arm_conservative(z, sysd, ab))
    arms["conservative"] = core.score("conservative", report, truth, wall, cpu)
    report, wall, cpu = core.timed(lambda: core.arm_sharp(z, sysd, ab))
    arms["sharp"] = core.score("sharp", report, truth, wall, cpu)
    report, wall, cpu = core.timed(lambda: core.arm_region(z, sysd, ab, box))
    arms["region"] = core.score("region", report, truth, wall, cpu)
    arms["region"]["box"] = [float(v) for v in box]
    (report, diag), wall, cpu = core.timed(
        lambda: core.arm_profile(z, sysd, ab, list(ab / sysd["S"]), core.CUT_PROFILE))
    arms["profile"] = core.score("profile", report, truth, wall, cpu)
    arms["profile"]["diag"] = diag

    e_true = core.true_error(sysd, z)
    source = dict(
        in_region=core.in_region(e_true, sysd["ids"], box),
        in_rectangle=core.in_rectangle(e_true, sysd["n"]),
        in_ball=core.in_ball(e_true, core.R_ball(sysd["n"])),
        in_profile_ball=core.in_ball(e_true, float(np.sqrt(core.CUT_PROFILE))),
        norm=float(np.sqrt((e_true ** 2).sum())),
    )
    return dict(id=core.vector_id(cell, fi, rep), cell=cell, fixture=fi,
                replicate=rep, n=sysd["n"], family=sysd["family"],
                sigma=sysd["sigma"], noise_key=core.KEY_PANEL,
                scale=[float(v) for v in (ab / sysd["S"])],
                z=[float(v) for v in z], truth=[float(v) for v in truth],
                targets=list(sysd["ids"]), arm_order=list(ARMS), arms=arms,
                source=source,
                elapsed_s=sum(arms[a]["elapsed_s"] for a in ARMS),
                cpu_s=sum(arms[a]["cpu_s"] for a in ARMS))


def work_panel(args):
    return one_vector(*args)


def work_fixed(args):
    cell, fi, rep = args
    return one_vector(cell, fi, rep, scale=FIXED_SCALE)


def panel_items():
    return [(core.vector_id(c, fi, rep), (c, fi, rep))
            for c in K.CELLS for fi in K.FIXTURES for rep in K.REPS]


def fixed_items():
    return [(core.vector_id(4, fi, rep), (4, fi, rep))
            for fi in K.FIXTURES for rep in K.REPS]


def do_run(workers):
    core.run_records(PANEL, panel_items(), work_panel, workers,
                     extra_manifest=K.run_extra("baseline", stage="panel"),
                     warmup=core.warm_caches)
    core.run_records(FIXED, fixed_items(), work_fixed, workers,
                     extra_manifest=K.run_extra("baseline", stage="fixed_scale",
                                                fixed_scale=FIXED_SCALE),
                     warmup=core.warm_caches)


def do_timing(n_vectors):
    """Single-process timing pass. Replicates 0.. of every cell and fixture
    until ``n_vectors`` vectors are covered."""
    core.warm_caches()
    per_cell_fixture = n_vectors // (len(K.CELLS) * len(K.FIXTURES))
    rows = []
    for c in K.CELLS:
        for fi in K.FIXTURES:
            for rep in range(per_cell_fixture):
                rows.append(one_vector(c, fi, rep))
    out = dict(kind="float64", pass_="single process, no workers",
               vectors=len(rows), replicates_per_cell_fixture=per_cell_fixture,
               per_arm={}, per_arm_by_cell={})
    for arm in ARMS:
        wall = [r["arms"][arm]["elapsed_s"] for r in rows]
        cpu = [r["arms"][arm]["cpu_s"] for r in rows]
        out["per_arm"][arm] = dict(
            mean_wall_s=float(np.mean(wall)), mean_cpu_s=float(np.mean(cpu)),
            median_wall_s=float(np.median(wall)), paper=PAPER_RUNTIME.get(arm))
        out["per_arm_by_cell"][arm] = {
            str(c): float(np.mean([r["arms"][arm]["elapsed_s"] for r in rows
                                   if r["cell"] == c])) for c in K.CELLS}
    out["ratio_region_over_sharp"] = (out["per_arm"]["region"]["mean_wall_s"]
                                      / out["per_arm"]["sharp"]["mean_wall_s"])
    K.write_out("baseline_timing", out)
    return out


# ---------------------------------------------------------------------------
# the check
# ---------------------------------------------------------------------------
def row(quantity, paper, got, decimals, counts=False):
    """One row of the comparison with the paper: the value is rounded to
    ``decimals`` places and compared with the printed one. ``counts=True``
    compares integers exactly (``decimals`` is then not used)."""
    if got is None:
        return dict(quantity=quantity, paper=paper, reproduced=None,
                    reproduced_full=None, equal=False,
                    note="not available from the records")
    if counts:
        equal = int(got) == int(paper)
        shown = int(got)
    else:
        shown = float(f"{got:.{decimals}f}")
        equal = shown == float(f"{paper:.{decimals}f}")
    return dict(quantity=quantity, paper=paper, reproduced=shown,
                reproduced_full=float(got) if not counts else int(got),
                equal=bool(equal))


def do_check():
    panel = core.load_records(PANEL)
    fixed = core.load_records(FIXED)
    summaries = {arm: K.summarize_arm(panel, arm) for arm in ARMS}
    fixed_sum = {arm: K.summarize_arm(fixed, arm, cells=(4,)) for arm in ARMS}

    rows = []
    problems = []

    # (1) Mean widths, per cell and pooled.
    for key in ("0", "1", "2", "3", "4", "5", "pooled"):
        for arm in ARMS:
            block = (summaries[arm]["pooled"] if key == "pooled"
                     else summaries[arm]["by_cell"][key])
            got = block["mean_width"] if block else None
            rows.append(row(f"mean width, cell {key}, {arm}",
                            PAPER_WIDTH[key][arm], got, 4))
            if block and key != "pooled":
                drift = abs(block["mean_width"] - block["mean_width_of_fixture_means"])
                if drift > 1e-12:
                    problems.append(f"cell {key} {arm}: mean over vectors and mean of "
                                    f"fixture means differ by {drift:.3e}")

    # (2) Gains.
    for key in ("0", "1", "2", "3", "4", "5", "pooled"):
        def mean(arm):
            block = (summaries[arm]["pooled"] if key == "pooled"
                     else summaries[arm]["by_cell"][key])
            return block["mean_width"] if block else None
        rows.append(row(f"gain region vs sharp, cell {key}", PAPER_RVS[key],
                        K.gain(mean("sharp"), mean("region")), 2))
        rows.append(row(f"gain region vs conservative, cell {key}", PAPER_RVC[key],
                        K.gain(mean("conservative"), mean("region")), 2))
        rows.append(row(f"sharp vs conservative, cell {key}", PAPER_SVC[key],
                        K.gain(mean("conservative"), mean("sharp")), 2))

    pooled = {arm: summaries[arm]["pooled"] for arm in ARMS}
    rows.append(row("region vs sharp, pooled sharp mean width", 0.2569,
                    pooled["sharp"]["mean_width"], 4))
    rows.append(row("region vs sharp, pooled region mean width", 0.2339,
                    pooled["region"]["mean_width"], 4))
    rows.append(row("profile vs sharp, pooled", 17.54,
                    K.gain(pooled["sharp"]["mean_width"],
                           pooled["profile"]["mean_width"]), 2))
    rows.append(row("profile joint coverage, vectors covered of 6000", 5994,
                    pooled["profile"]["joint_covered"], None, counts=True))
    rows.append(row("determinate decisions, sharp (% of 36000)", 72.49,
                    pooled["sharp"]["determinate_pct"], 2))
    rows.append(row("determinate decisions, region (% of 36000)", 76.17,
                    pooled["region"]["determinate_pct"], 2))
    for arm in ("conservative", "sharp", "region"):
        rows.append(row(f"false decisions on the panel, {arm}", 0,
                        pooled[arm]["false"], None, counts=True))

    transfer = K.decision_transfer(panel, "conservative", "sharp")
    rows.append(row("conservative abstentions made determinate and correct by sharp",
                    544, transfer["gained"] - transfer["gained_incorrect"],
                    None, counts=True))
    rows.append(row("the same, incorrect", 0, transfer["gained_incorrect"],
                    None, counts=True))
    rows.append(row("determinations of conservative lost by sharp", 0,
                    transfer["lost"], None, counts=True))
    rows.append(row("determinations reversed", 0, transfer["reversed"],
                    None, counts=True))

    # (3) The fixed-scale test.
    paper_fixed = dict(profile=(0.933, 9), sharp=(1.000, 0), region=(0.999, 1))
    for arm, (cov, false) in paper_fixed.items():
        block = fixed_sum[arm]["by_cell"]["4"]
        rows.append(row(f"cell 4 at a/S = 0.1, {arm} coverage", cov,
                        block["coverage"] if block else None, 3))
        rows.append(row(f"cell 4 at a/S = 0.1, {arm} false decisions of 6000", false,
                        block["false"] if block else None, None, counts=True))

    # (4) Region constants, bit for bit.
    const_ok, const_detail = True, []
    for rec in panel:
        if rec.get("status") != "OK":
            continue
        want = [float(v) for v in core.region_rules(rec["n"])["plugin"]["box"]]
        got = rec["arms"]["region"]["box"]
        if got != want:
            const_ok = False
            const_detail.append(dict(id=rec["id"], got=got, want=want))
            if len(const_detail) >= 5:
                break
    if not const_ok:
        problems.append("region constants differ from region_rules(n)['old']")

    # (5) Records and statuses.
    for name, recs, expect in (("panel", panel, 6000), ("fixed", fixed, 1000)):
        bad = [r["id"] for r in recs if r.get("status") != "OK"]
        if len(recs) != expect:
            problems.append(f"{name}: {len(recs)} records, expected {expect}")
        if bad:
            problems.append(f"{name}: {len(bad)} records not OK, first {bad[:5]}")
        for arm in ARMS:
            fb = [r["id"] for r in recs if r.get("status") == "OK"
                  and r["arms"][arm]["status"] != "interval"]
            if fb:
                problems.append(f"{name} {arm}: {len(fb)} non-interval reports, "
                                f"first {fb[:5]}")

    failed_rows = [r for r in rows if not r["equal"]]
    failed = bool(failed_rows) or not const_ok or bool(problems)

    # Runtime is reported and never decides whether the check passes.
    runtime = {}
    for arm in ARMS:
        runtime[arm] = dict(
            paper=PAPER_RUNTIME.get(arm),
            mean_wall_s_parallel_run=pooled[arm]["mean_elapsed_s"],
            mean_cpu_s_parallel_run=pooled[arm]["mean_cpu_s"])
    timing_path = K.out_json("baseline_timing")
    if timing_path.is_file():
        runtime["single_process_pass"] = core.read_json(timing_path)

    out = dict(
        kind="float64",
        verdict=("FAIL: the baseline does not reproduce the values printed in the paper"
                 if failed else
                 "PASS: the baseline reproduces the values printed in the paper"),
        failed=failed, rows=rows, rows_failed=failed_rows,
        region_constants_bit_identical=const_ok,
        region_constants_detail=const_detail,
        problems=problems, decision_transfer=transfer, runtime=runtime,
        summaries=summaries, fixed_summaries=fixed_sum,
        note=("The panel scale interval is a/S in [1e-4, 100] in cells 0, 1, 3 "
              "and 4 and [0.01, 1] in cells 2 and 5, as in the paper."))
    K.write_out("baseline", out)
    write_table(out)
    return out


def write_table(out):
    header = ["Quantity", "Paper", "Reproduced (rounded)", "Reproduced (full)", "Equal"]
    body = [[r["quantity"], r["paper"], r["reproduced"],
             r["reproduced_full"], "yes" if r["equal"] else "**no**"]
            for r in out["rows"]]
    text = ["# Baseline methods on the matched panel", "",
            K.md_table(header, body), "", out["verdict"], ""]
    if out["problems"]:
        text += ["Problems:", ""] + [f"- {p}" for p in out["problems"]] + [""]
    text += ["Runtime per observation vector (reported, not part of the check):", ""]
    rt = out["runtime"]
    single = rt.get("single_process_pass")
    text.append(K.md_table(
        ["Arm", "Paper (s)", "Single process (s)", "Parallel run wall (s)",
         "Parallel run CPU (s)"],
        [[arm, PAPER_RUNTIME.get(arm),
          (K.fmt(single["per_arm"][arm]["mean_wall_s"], 4) if single else None),
          K.fmt(rt[arm]["mean_wall_s_parallel_run"], 4),
          K.fmt(rt[arm]["mean_cpu_s_parallel_run"], 4)] for arm in ARMS]))
    text += ["", out["note"], ""]
    path = K.RESULTS / "baseline_table.md"
    path.write_text("\n".join(text))
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("run", "timing", "check"))
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--vectors", type=int, default=600)
    args = ap.parse_args()
    if args.command == "run":
        do_run(args.workers)
        print("run finished")
        return 0
    if args.command == "timing":
        out = do_timing(args.vectors)
        print(json.dumps(out["per_arm"], indent=2))
        return 0
    out = do_check()
    print(out["verdict"])
    for r in out["rows_failed"]:
        print("  MISMATCH", r["quantity"], "paper", r["paper"],
              "reproduced", r["reproduced"])
    for p in out["problems"]:
        print("  PROBLEM", p)
    return 3 if out["failed"] else 0


if __name__ == "__main__":
    sys.exit(main())
