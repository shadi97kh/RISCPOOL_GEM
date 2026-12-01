"""Tests of evalcore.py, the shared core of the analyses in this directory.

Run from the repository root, as a script or with pytest:

    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        python bounds/additional/tests/test_evalcore.py [T0 T5 ...]
    python -m pytest bounds/additional/tests -q

As a script it prints PASS / FAIL per check with the key numbers and exits
non-zero if any check fails; names such as ``T5`` select checks. The four
panel arms are compared with 12 stored records of the baseline panel
(``results/baseline_panel.jsonl.gz``); everything else (the ball bounds, other
cutoffs, the other calibration rules) is exercised on pilot draws (key 72) or
on synthetic input.

Nothing is written into the repository. The run_records tests (T9-T11) point
``core.RESULTS`` and ``core.LOGS`` at a temporary directory made with
``tempfile`` (set TMPDIR to choose where) and remove it at the end; T11 starts
this file again as a child process (``--child``) to kill a worker and to kill
a run.
"""
import sys
sys.dont_write_bytecode = True          # evalcore refuses to be imported otherwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    import evalcore as core     # must come before numpy (thread limits)
except RuntimeError as exc:
    if "pytest" not in sys.modules:
        raise
    # numpy was loaded earlier in this pytest session with more than one
    # thread; evalcore cannot be used in such a process.
    import pytest
    pytest.skip(f"evalcore cannot be imported in this process: {exc}",
                allow_module_level=True)

import contextlib
import fcntl
import functools
import io
import json
import math
import os
import shutil
import signal
import subprocess
import tempfile
import time

import numpy as np
from scipy.special import expit, logit
from scipy.stats import norm

I = core.I
PREFIX = core.HERE.relative_to(core.REPO).as_posix() + "/"   # 'bounds/additional/'
BASELINE_RUN = "baseline_panel"         # stored records of the four panel arms

# 12 saved panel records, two per cell (cell, fixture, replicate).
SAVED_IDS = [(0, 0, 0), (0, 3, 117), (1, 1, 42), (1, 4, 199), (2, 0, 5), (2, 2, 150),
             (3, 1, 9), (3, 3, 188), (4, 0, 0), (4, 4, 182), (5, 2, 100), (5, 0, 63)]
# Pilot (key-72) vectors: cells 1, 4, 5, two each (fixtures 0-4, replicates 0-9).
PILOT_IDS = [(1, 0, 0), (1, 3, 5), (4, 0, 0), (4, 2, 7), (5, 0, 0), (5, 4, 3)]
FIXED_ID = (4, 1, 2)            # cell 4 at the fixed scale a/S = 0.1
FIXED_SCALE = [0.1, 0.1]


# ----------------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def saved_records():
    """The 12 stored baseline records of SAVED_IDS (read only), keyed by id."""
    wanted = {core.vector_id(*key) for key in SAVED_IDS}
    found = {rec["id"]: rec for rec in core.load_records(BASELINE_RUN)
             if rec["id"] in wanted}
    assert set(found) == wanted
    return found


def endpoints(report):
    """Flat array [lower_0, lower_1, upper_0, upper_1] of a report."""
    return np.array([t["lower"] for t in report["targets"]] +
                    [t["upper"] for t in report["targets"]], dtype=float)


@functools.lru_cache(maxsize=None)
def pilot_bundle(cell, fi, rep, fixed=False):
    """All bounds of the 0.95 ball on one key-72 vector (computed once per test run)."""
    s = core.system(cell, fi)
    z = core.observation(cell, fi, rep, key=core.KEY_PILOT)
    scale = FIXED_SCALE if fixed else s["scale"]
    ab = core.scaled_ab(s, scale)
    key = core.KEY_INNER_FIXED if fixed else core.KEY_INNER
    (outer1, diag1), w1, c1 = core.timed(lambda: core.ball_outer(z, s, ab, 1))
    (outer16, diag16), w16, c16 = core.timed(lambda: core.ball_outer(z, s, ab, 16))
    (inner, local3, diag), wi, ci = core.timed(
        lambda: core.ball_inner(z, s, ab, scale, cell, fi, rep, diag16, diag1, key=key))
    return dict(s=s, z=z, scale=scale, ab=ab, key=key, outer1=outer1, diag1=diag1,
                outer16=outer16, diag16=diag16, inner=inner, local3=local3, diag=diag,
                cpu=dict(outer1=c1, outer16=c16, inner=ci))


# ----------------------------------------------------------------------------
# T0 environment and small helpers
# ----------------------------------------------------------------------------
def t0_environment():
    pools = core.one_thread_check()
    radii = [core.R_ball(n) for n in (3, 12, 30)]
    ok = [round(r, 4) for r in radii] == [2.7955, 4.5854, 6.6161]
    ok &= all(core.ball_cutoff(n) == core.R_ball(n) ** 2 or
              abs(core.ball_cutoff(n) - core.R_ball(n) ** 2) < 1e-14 for n in (3, 12, 30))
    same = True
    for scale in ([1e-4, 100], [0.01, 1], [0.1, 0.1], [0.1, 100], [1e-4, 0.1]):
        same &= core.starts_for(scale)[1] == math.sqrt(np.prod(scale))
        same &= core.starts_for(scale)[0] == scale[0] and core.starts_for(scale)[2] == scale[1]
    ok &= same
    ok &= abs(core.CUT_PROFILE - 5.023886187314888) < 1e-15
    ok &= (core.TAU, core.RHO, core.ALPHA, core.THRESHOLDS) == (0.6, 0.7, 0.05, [0.25, 0.5, 0.75])
    guards = import_guards()
    ok &= all(guards.values())
    n_pools = "threadpoolctl missing" if pools is None else f"{len(pools)} pools, all 1 thread"
    return ok, (f"{n_pools}; R_ball {[round(r, 4) for r in radii]}; "
                f"starts_for == sqrt(np.prod) form: {same}; "
                f"import guards (each started in a fresh interpreter): {guards}")


def import_guards():
    """Start fresh interpreters that break one import rule each and check that
    ``import evalcore`` refuses. Returns {check name: passed}."""
    here = str(core.HERE)
    names = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "NUMEXPR_NUM_THREADS")
    bare = {k: v for k, v in os.environ.items()
            if k not in names and k != "PYTHONDONTWRITEBYTECODE"}

    def run(code, env):
        return subprocess.run([sys.executable, "-c", code], env=env, cwd=str(core.REPO),
                              capture_output=True, text=True)

    results = {}
    # (1) bytecode flag not set: refused, and the .pyc Python just wrote is gone.
    #     Done on a copy of evalcore.py in a temporary directory, so that no
    #     __pycache__ appears in the repository even for a moment.
    copy_dir = Path(tempfile.mkdtemp(prefix="evalcore_test_import_")).resolve()
    try:
        shutil.copy(core.HERE / "evalcore.py", copy_dir / "evalcore.py")
        done = run(f"import sys; sys.path.insert(0, {str(copy_dir)!r}); import evalcore",
                   bare)
        results["no bytecode flag: refused, no .pyc left"] = (
            done.returncode != 0 and "dont_write_bytecode" in done.stderr
            and [path.name for path in copy_dir.iterdir()] == ["evalcore.py"])
    finally:
        shutil.rmtree(copy_dir, ignore_errors=True)
    # (2) numpy imported first, thread variables not exported
    quiet = dict(bare, PYTHONDONTWRITEBYTECODE="1")
    done = run(f"import sys, numpy; sys.path.insert(0, {here!r}); import evalcore", quiet)
    results["numpy first: refused"] = (done.returncode != 0
                                       and "before numpy" in done.stderr)
    # (3) numpy imported first, variables set afterwards: the environment looks
    #     right but the BLAS pool was created with all cores
    code = ("import sys, os, numpy\n"
            f"for name in {names!r}: os.environ[name] = '1'\n"
            f"sys.path.insert(0, {here!r}); import evalcore")
    done = run(code, quiet)
    if os.cpu_count() > 1:
        results["numpy first, variables set late: refused"] = (
            done.returncode != 0 and "more than one thread" in done.stderr)
    return results


# ----------------------------------------------------------------------------
# T1 observations and truths reproduce the stored panel records
# ----------------------------------------------------------------------------
def t1_observation():
    worst_z = 0.0
    worst_truth = 0.0
    identical = 0
    for key in SAVED_IDS:
        saved = saved_records()[core.vector_id(*key)]
        s = core.system(key[0], key[1])
        z = core.observation(*key, key=core.KEY_PANEL)
        identical += int(z.tolist() == saved["z"] and s["truth"].tolist() == saved["truth"])
        worst_z = max(worst_z, float(np.max(np.abs(z - np.array(saved["z"])))))
        worst_truth = max(worst_truth,
                          float(np.max(np.abs(s["truth"] - np.array(saved["truth"])))))
        e_true = core.true_error(s, z)
        if not np.allclose(expit(z + s["sigma"] * e_true), s["q"], rtol=0, atol=1e-15):
            identical -= 100
    # other keys use the cell, not the family, and differ from the panel draws
    z72 = core.observation(1, 0, 0, key=72)
    manual = logit(core.system(1, 0)["q"]) + core.rng(72, 1, 0, 0).normal(size=3) * 0.2
    other = z72.tolist() == manual.tolist() and \
        core.observation(0, 0, 0, key=72).tolist() != core.observation(1, 0, 0, key=72).tolist()
    # the key has no default, and only observation keys are accepted
    key_required = True
    try:
        core.observation(1, 0, 0)
        key_required = False
    except TypeError:
        pass
    try:
        core.observation(1, 0, 0, key=core.KEY_INNER)
        key_required = False
    except ValueError:
        pass
    # system / cell_config / region_rules hand out copies: edits do not persist
    s = core.system(4, 0)
    s["scale"][0] = 0.1
    s["ids"].append(5)
    s["f"]["a"] = -1.0
    s["n"] = 99
    again = core.system(4, 0)
    copies = (again["scale"] == [1e-4, 100.0] and again["ids"] == [0, 11]
              and again["f"]["a"] == 1.2 and again["n"] == 12 and again["x"] is s["x"])
    writeable = [name for name in ("x", "xp", "q", "truth", "truth_all", "ab")
                 if again[name].flags.writeable]
    writeable += [name for name, value in again["f"].items()
                  if isinstance(value, np.ndarray) and value.flags.writeable]
    copies &= writeable == []
    config = core.cell_config(4)
    config["ab"][0] = 0.5
    config["sigma"] = 9.0
    copies &= core.cell_config(4)["ab"] == [1e-4, 100] and core.cell_config(4)["sigma"] == 0.2
    copies &= core.C["cells"][4]["ab"] == [1e-4, 100]
    rules = core.region_rules(3)
    true_box = rules["dkw"]["box"]
    rules["dkw"]["box"] = (1, 2, 3)
    del rules["plugin"]
    copies &= core.region_rules(3)["dkw"]["box"] == true_box and "plugin" in core.region_rules(3)
    ok = (identical == len(SAVED_IDS) and worst_z == 0.0 and worst_truth == 0.0 and other
          and key_required and copies)
    return ok, (f"{identical}/12 records bit-identical (z, truth); "
                f"max |dz| {worst_z:.1e}, max |dtruth| {worst_truth:.1e}; "
                f"key-72 stream keyed by cell: {other}; observation() without key or "
                f"with a non-observation key raises: {key_required}; edits to the "
                f"results of system / cell_config / region_rules do not persist: {copies}")


# ----------------------------------------------------------------------------
# T2 the four panel arms and score() reproduce the stored records
# ----------------------------------------------------------------------------
def t2_panel_arms():
    worst = dict(conservative=0.0, sharp=0.0, region=0.0, profile=0.0)
    metrics_equal = True
    starts_equal = True
    for key in SAVED_IDS:
        by_name = saved_records()[core.vector_id(*key)]["arms"]
        s = core.system(key[0], key[1])
        z = core.observation(*key, key=core.KEY_PANEL)
        ab = s["ab"]
        box = core.region_rules(s["n"])["plugin"]["box"]
        profile, profile_diag = core.arm_profile(z, s, ab, s["scale"], core.CUT_PROFILE)
        reports = dict(conservative=core.arm_conservative(z, s, ab),
                       sharp=core.arm_sharp(z, s, ab),
                       region=core.arm_region(z, s, ab, box),
                       profile=profile)
        for name, report in reports.items():
            ref = by_name[name]
            saved_endpoints = np.array(ref["lower"] + ref["upper"])
            diff = float(np.max(np.abs(endpoints(report) - saved_endpoints)))
            worst[name] = max(worst[name], diff)
            sc = core.score(name, report, s["truth"], elapsed=0.5, cpu=0.25)
            width_tol = 1e-9 if name == "profile" else 1e-12
            metrics_equal &= (sc["joint_covered"] == ref["joint_covered"]
                              and sc["status"] == ref["status"]
                              and abs(sc["width"] - ref["width"]) <= width_tol
                              and sc["abstention"] == ref["abstention"]
                              and sc["false_decisions"] == ref["false_decisions"]
                              and sc["marginal_coverage"] == ref["marginal_coverage"]
                              and sc["decision_count"] == 6
                              and len(sc["decisions"]) == 6 and len(sc["false_flags"]) == 6
                              and sc["decisions"].count("undetermined") / 6 == ref["abstention"]
                              and sc["cpu_s"] == 0.25 and sc["elapsed_s"] == 0.5)
        saved_diag = by_name["profile"]["diag"]
        starts_equal &= (profile_diag["failed_starts"] == saved_diag["failed_starts"]
                         and profile_diag["starts"] == saved_diag["starts"] == 12)
    # synthetic reports: a fallback abstains everywhere; a wrong 'above' is flagged
    truth = np.array([0.3, 0.8])
    fb = core.score("fallback", core.R.fallback([0, 2], "test"), truth)
    synthetic = (fb["status"] == "fallback" and fb["width"] == 1.0 and fb["joint_covered"]
                 and fb["decisions"] == ["undetermined"] * 6 and fb["false_flags"] == [False] * 6)
    made = core.make_report([0, 2], [0.51, 0.76], [0.6, 0.9])
    sc = core.score("made", made, truth)
    synthetic &= (made["status"] == "interval" and made["targets"][1] ==
                  dict(target_index=2, lower=0.76, upper=0.9))
    synthetic &= (sc["decisions"] == ["above", "above", "below", "above", "above", "above"]
                  and sc["false_flags"] == [False, True, False, False, False, False]
                  and sc["false_decisions"] == 1 and not sc["joint_covered"]
                  and sc["abstention"] == 0.0)
    value, wall, cpu = core.timed(lambda: 41 + 1)
    synthetic &= value == 42 and wall >= 0 and cpu >= 0
    ok = (worst["conservative"] <= 1e-12 and worst["sharp"] <= 1e-12
          and worst["region"] <= 1e-12 and worst["profile"] <= 1e-9
          and metrics_equal and starts_equal and synthetic)
    return ok, (f"synthetic score / make_report / timed checks: {synthetic}; "
                "max |endpoint diff| vs stored: " +
                ", ".join(f"{k} {v:.2e}" for k, v in worst.items()) +
                f"; score() metrics equal: {metrics_equal}; "
                f"profile failed_starts/starts equal: {starts_equal}")


# ----------------------------------------------------------------------------
# T3 region rules
# ----------------------------------------------------------------------------
def t3_region_rules():
    ok = True
    independent_ok = True
    notes = []
    for n, cell in ((3, 0), (12, 3), (30, 5)):
        saved_id = [key for key in SAVED_IDS if key[0] == cell][0]
        saved_box = saved_records()[core.vector_id(*saved_id)]["arms"]["region"]["box"]
        rules = core.region_rules(n)
        plugin = rules["plugin"]
        ok &= plugin["box"] == tuple(saved_box)
        ok &= plugin["box"] == core.G.calibrate(n, 2, 0.05, tau=0.6, rho=0.7)
        ok &= [rules[r]["j"] for r in core.RULES] == [190000, 190001, 190362, 190960, 190979]
        ok &= all(rules[r]["in_sample_count"] >= rules[r]["j"] for r in core.RULES[1:])
        kappas = [rules[r]["kappa"] for r in core.RULES]
        ok &= all(a < b for a, b in zip(kappas, kappas[1:]))
        ok &= rules["dkw"]["eps"] == 0.004798525912188082
        ok &= abs(plugin["order_statistic"] - plugin["kappa"]) <= 1e-13
        z0 = float(norm.isf(0.025))
        for r in core.RULES[1:]:
            zT, zO, Rr = rules[r]["box"]
            ok &= abs(zT / zO - 0.6) < 1e-15 and abs(zO / z0 - rules[r]["kappa"]) < 1e-15
        # membership helper agrees with the calibration count on synthetic draws
        draws = np.random.default_rng(12345).standard_normal((4000, n))
        mT, mO, nr = core.gauge_parts(np.abs(draws), 2)
        by_count = core.count_in_box(mT, mO, nr, rules["dkw"]["box"])
        by_helper = sum(core.in_region(e, [0, 1], rules["dkw"]["box"]) for e in draws)
        ok &= by_count == by_helper
        # independent in-sample count: explicit membership of the raw seed-7
        # calibration draws, coordinate by coordinate, not via gauge_parts
        raw = np.abs(np.random.default_rng(7).standard_normal((200_000, n)))
        raw_norm = np.sqrt((raw ** 2).sum(axis=1))
        for r in core.RULES:
            zT, zO, Rr = rules[r]["box"]
            inside = raw_norm <= Rr
            for column in range(n):
                inside &= raw[:, column] <= (zT if column < 2 else zO)
            independent_ok &= int(inside.sum()) == rules[r]["in_sample_count"]
        del raw
        notes.append(f"n={n}: plug-in count {plugin['in_sample_count']}, counts "
                     f"{[rules[r]['in_sample_count'] for r in core.RULES[1:]]}, kappa "
                     f"{[round(k, 6) for k in kappas]}, nextafter "
                     f"{[rules[r]['nextafter_steps'] for r in core.RULES[1:]]}")
    plugin_counts = [core.region_rules(n)["plugin"]["in_sample_count"] for n in (3, 12, 30)]
    ok &= plugin_counts == [190000, 190000, 189999]
    e = np.array([0.5, -1.0, 2.0])
    ok &= core.in_ball(e, math.sqrt(5.25)) and not core.in_ball(e, 2.29)
    ok &= core.in_rectangle(e, 3) and not core.in_rectangle(np.array([0.0, 2.4, 0.0]), 3)
    ok &= core.in_region(e, [0, 2], (2.0, 1.0, 2.3)) and not core.in_region(e, [0, 1], (2.0, 1.0, 2.3))
    ok &= independent_ok
    return ok, ("plug-in boxes bit-identical to stored; j = 190000/190001/190362/190960/190979; "
                f"in-sample counts equal an independent count on the raw draws for all "
                f"15 rule / n pairs: {independent_ok}; "
                f"eps = {core.region_rules(3)['dkw']['eps']!r}; " + " | ".join(notes))


# ----------------------------------------------------------------------------
# T4 optimizer copy equals constrained_extrema; local3 equals arm_profile
# ----------------------------------------------------------------------------
def t4_optimizer_copy():
    worst_response = 0.0
    worst_parameters = 0.0
    flags_equal = True
    records_equal = 0               # fits equal to the original in every field
    only_ratio_differs = True       # without start_a_ratio only that field may differ
    compared = 0
    local3_equal = True
    for key in PILOT_IDS:
        b = pilot_bundle(*key)
        s, z, ab = b["s"], b["z"], b["ab"]
        cut = core.ball_cutoff(s["n"])
        starts = core.starts_for(b["scale"])
        for target in s["ids"]:
            ref = core.constrained_extrema(z, s["sigma"], s["x"], s["xp"], ab, target, starts,
                                         cutoff=cut, maxiter=300, ftol=1e-10)
            rows = iter(ref["fits"])
            for sign in (1, -1):
                for ar in starts:
                    row = next(rows)
                    mine = core.slsqp_extremum(z, s["sigma"], s["x"], s["xp"], ab, target, sign,
                                             core.standard_t0(z, s, ab, ar), cut,
                                             start_a_ratio=ar)
                    records_equal += int(mine == row and sorted(mine) == sorted(row))
                    if compared % 12 == 0:      # the first fit of every vector
                        bare = core.slsqp_extremum(z, s["sigma"], s["x"], s["xp"], ab, target,
                                                 sign, core.standard_t0(z, s, ab, ar), cut)
                        differing = [name for name in row if bare[name] != row[name]]
                        only_ratio_differs &= differing in ([], ["start_a_ratio"])
                    worst_response = max(worst_response, abs(mine["response"] - row["response"]))
                    worst_parameters = max(worst_parameters, float(np.max(np.abs(
                        np.array(mine["parameters"]) - np.array(row["parameters"])))))
                    flags_equal &= (mine["success"] == row["success"]
                                    and mine["side"] == row["side"]
                                    and mine["status"] == row["status"]
                                    and mine["iterations"] == row["iterations"])
                    compared += 1
        profile, profile_diag = core.arm_profile(z, s, ab, b["scale"], cut)
        local3_equal &= (profile["status"] == b["local3"]["status"]
                         and endpoints(profile).tolist() == endpoints(b["local3"]).tolist()
                         and profile_diag == b["diag"]["local3"])
    ok = (worst_response <= 1e-12 and flags_equal and local3_equal and compared == 72
          and records_equal == compared and only_ratio_differs)
    return ok, (f"{compared} fits: max |response diff| {worst_response:.2e}, "
                f"max |parameter diff| {worst_parameters:.2e}, success/status/iterations equal: "
                f"{flags_equal}; {records_equal}/{compared} fit records equal to the original "
                f"in every field (start_a_ratio passed through); without start_a_ratio only "
                f"that field can differ: {only_ratio_differs}; "
                f"local3 == arm_profile(cutoff=chi2_n(.95)) exactly: {local3_equal}")


# ----------------------------------------------------------------------------
# T5 ball bounds: nesting, distinct starts, re-evaluation of the argmax, random stream
# ----------------------------------------------------------------------------
def t5_ball_bounds():
    ok = True
    worst_nest_inner = -np.inf      # most positive violation inner outside outer-16
    worst_nest_outer = -np.inf      # most positive violation outer-16 outside outer
    worst_recheck_solve = 0.0
    worst_recheck_physical = 0.0
    distinct = []
    statuses = set()
    bundles = [pilot_bundle(*key) for key in PILOT_IDS] + [pilot_bundle(*FIXED_ID, fixed=True)]
    for b in bundles:
        s, z, ab = b["s"], b["z"], b["ab"]
        n = s["n"]
        Rn = core.R_ball(n)
        statuses |= {b["outer1"]["status"], b["outer16"]["status"], b["inner"]["status"]}
        inner, o16, o1 = endpoints(b["inner"]), endpoints(b["outer16"]), endpoints(b["outer1"])
        sign = np.array([1, 1, -1, -1])          # lower endpoints, then upper endpoints
        worst_nest_inner = max(worst_nest_inner, float(np.max(sign * (o16 - inner))))
        worst_nest_outer = max(worst_nest_outer, float(np.max(sign * (o1 - o16))))
        diag = json.loads(json.dumps(I.json_safe(b["diag"]), allow_nan=False))   # as stored
        distinct.append(diag["n_distinct_min"])
        for ep in diag["endpoints"]:
            position = s["ids"].index(ep["target_index"])
            reported = b["inner"]["targets"][position]["lower" if ep["side"] == 0 else "upper"]
            e = np.array(ep["best"]["e"])
            a = ep["best"]["a"]
            q = expit(z + s["sigma"] * e)
            by_solve = I.solve_shift(q, s["x"], s["xp"], a)["response"][ep["target_index"]]
            beta = 0.2
            K = (a / (1 + beta)) * (1 - q) / q
            M = a + s["x"] @ q
            by_physical = core.physical(K, s["xp"], M, beta)[1][ep["target_index"]]
            worst_recheck_solve = max(worst_recheck_solve, abs(by_solve - reported))
            worst_recheck_physical = max(worst_recheck_physical, abs(by_physical - reported))
            ok &= ep["best"]["value"] == reported
            ok &= math.sqrt(float(e @ e)) <= Rn and ab[0] <= a <= ab[1]
            ok &= ep["n_starts"] == 29 and ep["n_dropped"] == 0 and ep["drop_errors"] == []
    ok &= statuses == {"interval"}
    ok &= worst_nest_inner <= 1e-9 and worst_nest_outer <= 1e-9
    ok &= worst_recheck_solve <= 1e-10 and worst_recheck_physical <= 1e-10
    ok &= min(distinct) >= 20 and distinct[:-1] == [29] * len(PILOT_IDS) and distinct[-1] == 24

    # random_starts: reproducible, documented stream order
    cell, fi, rep, target, side, n = 4, 2, 7, 11, 1, 12
    scale = core.system(cell, fi)["scale"]
    first = core.random_starts(cell, fi, rep, target, side, n, scale)
    again = core.random_starts(cell, fi, rep, target, side, n, scale)
    longer = core.random_starts(cell, fi, rep, target, side, n, scale, count=24)
    g = np.random.default_rng(np.random.SeedSequence([2027092102, 73, cell, fi, rep, target, side]))
    stream_ok = len(first) == 20 and len(longer) == 24
    for s_index in range(20):
        d = g.standard_normal(n)
        u = g.random()
        v = g.random()
        e_ref = core.R_ball(n) * u ** (1 / n) * d / np.linalg.norm(d)
        if s_index <= 11:
            a_ref = math.exp(math.log(scale[0]) + v * math.log(scale[1] / scale[0]))
        else:
            a_ref = scale[0] if s_index <= 15 else scale[1]
        e, a_ratio = first[s_index]
        stream_ok &= bool(np.allclose(e, e_ref, rtol=1e-14, atol=0)) and a_ratio == a_ref
        stream_ok &= e.tolist() == again[s_index][0].tolist() == longer[s_index][0].tolist()
        stream_ok &= a_ratio == again[s_index][1] == longer[s_index][1]
        stream_ok &= math.sqrt(float(e @ e)) <= core.R_ball(n) * (1 + 1e-12)
    other_key = core.random_starts(cell, fi, rep, target, side, n, scale, key=76)
    stream_ok &= other_key[0][0].tolist() != first[0][0].tolist()
    ok &= stream_ok

    # witness sources unavailable: 4 starts per endpoint replaced by random s = 20..23
    b = pilot_bundle(*PILOT_IDS[0])
    s, z = b["s"], b["z"]
    inner_nw, local3_nw, diag_nw = core.ball_inner(z, s, b["ab"], b["scale"], *PILOT_IDS[0],
                                                 None, dict(status="fallback"))
    replaced_ok = all(ep["witness_replaced"] == 4 and ep["n_starts"] == 29
                      and ep["n_distinct"] == 29 and len(ep["witness_errors"]) == 2
                      for ep in diag_nw["endpoints"])
    replaced_ok &= diag_nw["witness_failures"] == 16
    replaced_ok &= endpoints(local3_nw).tolist() == endpoints(b["local3"]).tolist()
    replaced_ok &= float(np.max(np.abs(endpoints(inner_nw) - endpoints(b["inner"])))) <= 1e-6
    replaced_ok &= float(np.max(np.array([1, 1, -1, -1]) *
                                (endpoints(b["outer16"]) - endpoints(inner_nw)))) <= 1e-9
    ok &= replaced_ok

    # re-evaluation of the candidates: an unexpected exception is not swallowed,
    # an expected numerical failure is dropped, counted and its text is kept
    original_value = core.feasible_value
    calls = {"n": 0, "fail_at": None}

    def defect(z_, s_, ab_, target, e, a, radius=None):
        if np.any(np.asarray(e) != 0):
            raise TypeError("injected defect")
        return original_value(z_, s_, ab_, target, e, a, radius)

    def numerical(z_, s_, ab_, target, e, a, radius=None):
        calls["n"] += 1
        if calls["n"] == calls["fail_at"]:
            raise I.NumericalFailure("injected numerical failure")
        return original_value(z_, s_, ab_, target, e, a, radius)

    core.feasible_value = defect
    try:
        core.ball_inner(z, s, b["ab"], b["scale"], *PILOT_IDS[0], None, None)
        defect_propagates = False
    except TypeError as exc:
        defect_propagates = "injected defect" in str(exc)
    finally:
        core.feasible_value = original_value
    calls["fail_at"] = 3                 # the third candidate of the first endpoint
    core.feasible_value = numerical
    try:
        inner_drop, _, diag_drop = core.ball_inner(z, s, b["ab"], b["scale"], *PILOT_IDS[0],
                                                 None, None)
    finally:
        core.feasible_value = original_value
    first = diag_drop["endpoints"][0]
    drop_ok = (defect_propagates and diag_drop["dropped_candidates"] == 1
               and first["n_dropped"] == 1 and len(first["drop_errors"]) == 1
               and first["drop_errors"][0].startswith("standard:hi: ")
               and "injected numerical failure" in first["drop_errors"][0]
               and all(ep["drop_errors"] == [] for ep in diag_drop["endpoints"][1:])
               and inner_drop["status"] == "interval"
               and float(np.max(np.abs(endpoints(inner_drop) - endpoints(inner_nw)))) <= 1e-6)
    ok &= drop_ok

    # a ring call that raises turns the whole outer report into the fallback
    original = core.G.response_bounds_region
    calls = {"n": 0}

    def failing(*args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 5:
            raise I.NumericalFailure("injected failure")
        return original(*args, **kwargs)

    core.G.response_bounds_region = failing
    try:
        report_fb, diag_fb = core.ball_outer(z, s, b["ab"], 16)
    finally:
        core.G.response_bounds_region = original
    fallback_ok = (report_fb["status"] == "fallback" and diag_fb["status"] == "fallback"
                   and diag_fb["targets"] is None and calls["n"] == 5
                   and all(t["lower"] == 0.0 and t["upper"] == 1.0 for t in report_fb["targets"]))
    rings = core.ring_schedule(12, 16)
    Rn = core.R_ball(12)
    fallback_ok &= (len(rings) == 16 and rings[0][1] == Rn and rings[-1][2] == Rn
                    and all(abs(rings[k][1] - Rn * math.cos(math.pi / 2 * k / 16)) < 1e-15
                            and abs(rings[k][2] - Rn * math.sin(math.pi / 2 * (k + 1) / 16)) < 1e-15
                            for k in range(16))
                    and core.ring_schedule(12, 1) == [(1, Rn, Rn)]
                    and b["diag16"]["calls"] == 32 and b["diag1"]["calls"] == 1)
    ok &= fallback_ok
    return ok, (f"witness-unavailable replacement ok: {replaced_ok}; injected TypeError in the "
                f"re-evaluation propagates and an injected NumericalFailure is dropped with its "
                f"text kept: {drop_ok}; injected ring failure gives "
                f"fallback and ring schedule ok: {fallback_ok}; "
                f"{len(bundles)} vectors x 4 endpoints: max(inner outside outer-16) "
                f"{worst_nest_inner:.2e}, max(outer-16 outside outer) {worst_nest_outer:.2e} "
                f"(negative = strictly inside); n_distinct {distinct} (last = fixed scale); "
                f"argmax re-evaluation: solve_shift {worst_recheck_solve:.2e}, physical "
                f"{worst_recheck_physical:.2e}; random_starts stream order ok: {stream_ok}")


# ----------------------------------------------------------------------------
# T6 witness starts
# ----------------------------------------------------------------------------
def t6_shrink_rule():
    """The shrink rule of the witness start on synthetic vectors, each branch
    against the value computed here by hand."""
    radius = 2.0
    checks = []
    # (1) inside the ball: unchanged
    e = np.array([1.0, -1.0, 0.5])
    checks.append(core._shrink_into_ball(e, 0, radius).tolist() == e.tolist())
    # (2) outside, |e_target| < radius: e_target kept, the others scaled to
    #     norm sqrt(radius^2 - e_target^2)
    e = np.array([-1.2, 3.0, -4.0])
    out = core._shrink_into_ball(e, 0, radius)
    room = math.sqrt(radius ** 2 - 1.2 ** 2)
    checks.append(out[0] == -1.2 and np.allclose(out[1:], np.array([3.0, -4.0]) * room / 5.0,
                                                 rtol=1e-15, atol=0)
                  and abs(math.sqrt(float(out @ out)) - radius) < 1e-15)
    # the target may be any coordinate
    out = core._shrink_into_ball(np.array([3.0, 1.2, -4.0]), 1, radius)
    checks.append(out[1] == 1.2 and np.allclose(out[[0, 2]], np.array([3.0, -4.0]) * room / 5.0,
                                                rtol=1e-15, atol=0))
    # (3) outside, |e_target| >= radius: the whole vector scaled to norm radius
    for e_target in (2.0, -2.0, 3.0):
        e = np.array([0.3, e_target, -0.4])
        out = core._shrink_into_ball(e, 1, radius)
        norm = math.sqrt(0.25 + e_target ** 2)
        checks.append(bool(np.allclose(out, e * radius / norm, rtol=1e-15, atol=0)))
    # exactly on the sphere along the target axis: unchanged
    e = np.array([0.0, 0.0, -2.0])
    checks.append(core._shrink_into_ball(e, 2, radius).tolist() == e.tolist())
    # the input is not modified
    e = np.array([-1.2, 3.0, -4.0])
    core._shrink_into_ball(e, 0, radius)
    checks.append(e.tolist() == [-1.2, 3.0, -4.0])
    return all(checks), len(checks)


def t6_witness():
    ok = True
    shrink_ok, shrink_cases = t6_shrink_rule()
    ok &= shrink_ok
    pinned = 0                      # witness starts with pin b < R_n: e_target = -/+b exactly
    scaled = 0                      # pin b = R_n and other coordinates non-zero: whole vector
    on_axis = 0                     # pin b = R_n and other coordinates zero: e_target = -/+R_n
    built = 0
    at_least_standard = 0
    strictly_better = 0
    within_1e9 = 0
    endpoints_seen = 0
    for key in PILOT_IDS:
        b = pilot_bundle(*key)
        s, z, ab = b["s"], b["z"], b["ab"]
        Rn = core.R_ball(s["n"])
        for position, target in enumerate(s["ids"]):
            for side in (0, 1):
                for diag in (b["diag16"], b["diag1"]):
                    row = diag["targets"][position]["lower" if side == 0 else "upper"]
                    e, a_rule, a_other = core.witness_start(z, s, ab, target, side,
                                                          row["b"], row["rho"], row["r"])
                    built += 1
                    ok &= bool(np.all(np.isfinite(e))) and len(e) == s["n"]
                    norm = math.sqrt(float(e @ e))
                    ok &= norm <= Rn * (1 + 1e-12)
                    signed = -e[target] if side == 0 else e[target]
                    others_zero = not np.any(np.delete(e, target))
                    if row["b"] < Rn:
                        # e_target is never changed when |e_target| < R_n
                        pinned += 1
                        ok &= signed == row["b"]
                    elif others_zero:
                        on_axis += 1
                        ok &= signed == Rn
                    else:
                        # b = R_n: (e_others, -/+R_n) has norm > R_n and is scaled as
                        # a whole, so it ends on the sphere with 0 < |e_target| < R_n
                        scaled += 1
                        ok &= 0 < signed < Rn and abs(norm - Rn) <= 1e-12 * Rn
                    ok &= {a_rule, a_other} == {float(ab[0]), float(ab[1])}
                    expect_high = (row["r"] >= 1) if side == 0 else (row["r"] < 1)
                    ok &= a_rule == float(ab[1] if expect_high else ab[0])
        for ep in b["diag"]["endpoints"]:
            best = ep["group_best"]
            witness = [best[g] for g in ("witness16", "witness1") if g in best]
            ok &= ep["witness_replaced"] == 0 and len(witness) > 0
            if not witness:
                continue
            if ep["side"] == 0:
                gain = best["standard"] - min(witness)      # > 0: witness more extreme
            else:
                gain = max(witness) - best["standard"]
            endpoints_seen += 1
            at_least_standard += int(gain >= 0)
            strictly_better += int(gain > 1e-9)
            within_1e9 += int(gain >= -1e-9)
    ok &= at_least_standard >= 1 and pinned + scaled + on_axis == built
    return ok, (f"shrink rule on {shrink_cases} synthetic cases (unchanged inside; others "
                f"scaled when |e_target| < R; whole vector when |e_target| >= R): {shrink_ok}; "
                f"{built} witness starts built, all finite with ||e|| <= R_n(1+1e-12): "
                f"{pinned} with pin b < R_n have e_target = -/+b exactly, {scaled} with "
                f"b = R_n were scaled as a whole onto the sphere, {on_axis} with b = R_n "
                f"sit on the axis; witness-started fits at least as extreme as the 3 standard "
                f"starts on {at_least_standard}/{endpoints_seen} endpoints (exact comparison), "
                f"{within_1e9}/{endpoints_seen} within 1e-9, better by more than 1e-9 on "
                f"{strictly_better}/{endpoints_seen}")


# ----------------------------------------------------------------------------
# T7 c = 0 interval and calibrated sharp rectangle
# ----------------------------------------------------------------------------
def t7_plugin_and_sharp_cal():
    worst_plugin = 0.0
    worst_bonferroni = 0.0
    worst_small = 0.0
    guard_low, guard_high = np.inf, -np.inf     # margins of sharp_cal(1e-14) around plugin
    nested = True
    zero_fallbacks = 0
    for cell in range(6):
        key = (cell, cell % 5, 1)
        s = core.system(key[0], key[1])
        z = core.observation(*key, key=core.KEY_PILOT)
        ab = s["ab"]
        plug = core.plugin_interval(z, s, ab)
        zero, zero_diag = core.arm_profile(z, s, ab, s["scale"], 0.0)
        zero_fallbacks += int(zero["status"] != "interval")
        worst_plugin = max(worst_plugin, float(np.max(np.abs(endpoints(plug) - endpoints(zero)))))
        crit = float(norm.isf(core.ALPHA / (2 * s["n"])))
        worst_bonferroni = max(worst_bonferroni, float(np.max(np.abs(
            endpoints(core.arm_sharp_cal(z, s, ab, crit)) - endpoints(core.arm_sharp(z, s, ab))))))
        worst_small = max(worst_small, float(np.max(np.abs(
            endpoints(core.arm_sharp_cal(z, s, ab, 1e-9)) - endpoints(plug)))))
        nested &= core.arm_sharp_cal(z, s, ab, 0.0) == plug
        # documented jump at zc -> 0+: report_box's output guard of about 1e-10
        margin = np.array([1, 1, -1, -1]) * (endpoints(plug)
                                             - endpoints(core.arm_sharp_cal(z, s, ab, 1e-14)))
        guard_low = min(guard_low, float(margin.min()))
        guard_high = max(guard_high, float(margin.max()))
        previous = endpoints(plug)
        for zc in (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0):
            current = endpoints(core.arm_sharp_cal(z, s, ab, zc))
            nested &= bool(np.all(current[:2] <= previous[:2] + 1e-12)
                           and np.all(current[2:] >= previous[2:] - 1e-12))
            previous = current
        # the point interval uses a single solve
        point = core.plugin_interval(z, s, core.scaled_ab(s, FIXED_SCALE))
        nested &= all(t["lower"] == t["upper"] for t in point["targets"])
    saturated = core.arm_sharp_cal(z, s, ab, 1e4)
    nested &= saturated["status"] == "fallback"
    # documented failure semantics: a solve_shift failure propagates at zc = 0
    # (arm FAILED), and an invalid half-width raises InvalidInput
    original_solve = I.solve_shift

    def failing_solve(*args, **kwargs):
        raise I.NumericalFailure("injected")

    I.solve_shift = failing_solve
    try:
        core.arm_sharp_cal(z, s, ab, 0.0)
        semantics = False
    except I.NumericalFailure:
        semantics = True
    finally:
        I.solve_shift = original_solve
    for bad in (-1.0, float("nan")):
        try:
            core.arm_sharp_cal(z, s, ab, bad)
            semantics = False
        except I.InvalidInput:
            pass
    ok = (worst_plugin <= 1e-9 and worst_bonferroni <= 1e-12 and worst_small <= 1e-6
          and nested and zero_fallbacks == 0 and semantics
          and 0 < guard_low and guard_high <= 2e-10)
    return ok, (f"zc = 0 propagates a solve_shift failure, negative / NaN zc raise "
                f"InvalidInput: {semantics}; sharp_cal(1e-14) contains the zc = 0 interval "
                f"with margins in [{guard_low:.2e}, {guard_high:.2e}] (output guard); "
                f"6 key-72 vectors: max |plugin - profile(cutoff=0)| {worst_plugin:.2e} "
                f"({zero_fallbacks} fallbacks at cutoff 0); max |sharp_cal(Bonferroni z) - sharp| "
                f"{worst_bonferroni:.2e}; max |sharp_cal(1e-9) - plugin| {worst_small:.2e}; "
                f"nested in zc and zc=0 is the plugin interval: {nested}")


# ----------------------------------------------------------------------------
# T8 vectorized responses agree with solve_shift
# ----------------------------------------------------------------------------
def t8_responses_batch():
    generator = np.random.default_rng(20261119)
    worst = 0.0
    worst_r = 0.0
    rows_total = 0
    unconverged = 0
    iterations = 0
    for cell, rows in ((1, 600), (2, 200), (4, 600), (5, 600)):
        s = core.system(cell, 2)
        z = core.observation(cell, 2, 4, key=core.KEY_PILOT)
        n = s["n"]
        directions = generator.standard_normal((rows, n))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        radius = generator.choice([0.0, 1.0, 3.0, core.R_ball(n), 6.6], size=rows)
        E = directions * radius[:, None]
        a = generator.choice([1.2e-3, 0.12, 1.2, 12.0, 1200.0], size=rows,
                             p=[0.35, 0.1, 0.1, 0.1, 0.35])
        r, resp, info = core.responses_batch(E, a, z, s["sigma"], s["x"], s["xp"], return_info=True)
        unconverged += info["not_converged"]
        iterations = max(iterations, info["iterations"])
        for k in range(rows):
            ref = I.solve_shift(expit(z + s["sigma"] * E[k]), s["x"], s["xp"], float(a[k]))
            worst = max(worst, float(np.max(np.abs(resp[k] - np.array(ref["response"])))))
            worst_r = max(worst_r, abs(r[k] / ref["r"] - 1))
        rows_total += rows

    # A row's result must not depend on the batch, to the last bit: one row at
    # a time, slices and a permutation, at the smallest scale (where the BLAS
    # product used before differed on most rows), for n = 3, 12 and 30.
    compared = 0
    differing = 0
    for cell in (1, 4, 5):
        s = core.system(cell, 1)
        n = s["n"]
        z = core.observation(cell, 1, 5, key=core.KEY_PILOT)
        rows = 1001
        directions = generator.standard_normal((rows, n))
        directions /= np.linalg.norm(directions, axis=1)[:, None]
        E = directions * (core.R_ball(n) * generator.random((rows, 1)))
        low = float(s["ab"][0])
        mixed = generator.choice([low, float(s["ab"][1])], size=rows)
        for a in (low, mixed):
            def scale_of(index):
                return a if np.isscalar(a) else a[index]

            r_all, resp_all = core.responses_batch(E, a, z, s["sigma"], s["x"], s["xp"])
            for k in range(150):
                r_one, resp_one = core.responses_batch(E[k:k + 1], scale_of(slice(k, k + 1)),
                                                     z, s["sigma"], s["x"], s["xp"])
                compared += 1
                differing += int(r_one[0] != r_all[k]
                                 or resp_one[0].tolist() != resp_all[k].tolist())
            for begin, stop in ((0, 7), (3, 500), (501, 514), (5, 6), (17, 1001)):
                part = slice(begin, stop)
                r_part, resp_part = core.responses_batch(E[part], scale_of(part), z, s["sigma"],
                                                       s["x"], s["xp"])
                compared += stop - begin
                differing += int(np.sum((r_part != r_all[part])
                                        | np.any(resp_part != resp_all[part], axis=1)))
            order = generator.permutation(rows)
            r_perm, resp_perm = core.responses_batch(E[order], scale_of(order), z, s["sigma"],
                                                   s["x"], s["xp"])
            compared += rows
            differing += int(np.sum((r_perm != r_all[order])
                                    | np.any(resp_perm != resp_all[order], axis=1)))

    # invalid input and non-convergence are errors, with or without return_info
    s = core.system(1, 0)
    z = core.observation(1, 0, 0, key=core.KEY_PILOT)
    good = np.zeros((2, 3))
    with_nan = good.copy()
    with_nan[1, 0] = np.nan
    with_inf = good.copy()
    with_inf[0, 2] = np.inf
    refused = 0
    cases = [(with_nan, 1.2, z), (with_inf, 1.2, z), (good, np.nan, z), (good, 0.0, z),
             (good, -1.0, z), (good, np.array([1.2, -1.2]), z), (good, np.inf, z),
             (good, 1.2, z * np.nan), (good, np.array([1.2, 1.2, 1.2]), z)]
    for E_bad, a_bad, z_bad in cases:
        for want_info in (False, True):
            try:
                core.responses_batch(E_bad, a_bad, z_bad, s["sigma"], s["x"], s["xp"],
                                   return_info=want_info)
            except I.InvalidInput:
                refused += 1
    try:
        core.responses_batch(good, 1.2, z, float("nan"), s["x"], s["xp"])
    except I.InvalidInput:
        refused += 1
    original_dot = core._row_dot
    state = {"calls": 0}

    def noisy_dot(M, w):                 # a residual that never settles
        state["calls"] += 1
        return original_dot(M, w) * (1.0 + 1e-7 * (state["calls"] % 3))

    core._row_dot = noisy_dot
    not_converged_raises = 0
    try:
        for want_info in (False, True):
            try:
                core.responses_batch(good, 1.2, z, s["sigma"], s["x"], s["xp"],
                                   return_info=want_info)
            except I.NumericalFailure as exc:
                not_converged_raises += int("not converged" in str(exc))
    finally:
        core._row_dot = original_dot
    r_empty, resp_empty = core.responses_batch(np.zeros((0, 3)), 1.2, z, s["sigma"],
                                             s["x"], s["xp"])
    errors_ok = (refused == 2 * len(cases) + 1 and not_converged_raises == 2
                 and r_empty.shape == (0,) and resp_empty.shape == (0, 3))
    ok = (worst <= 1e-11 and unconverged == 0 and rows_total == 2000 and differing == 0
          and errors_ok)
    return ok, (f"{rows_total} rows (n = 3, 12, 30; a from 1.2e-3 to 1200; ||e|| up to 6.6): "
                f"max |response diff| {worst:.2e}, max relative r diff {worst_r:.2e}, "
                f"not converged {unconverged}, at most {iterations} Newton iterations; "
                f"batch independence, bit for bit: {differing} of {compared} rows differ "
                f"between the full batch and single-row / sliced / permuted batches; "
                f"{refused} invalid inputs raise InvalidInput and a non-converging solve "
                f"raises NumericalFailure with and without return_info: {errors_ok}")


# ----------------------------------------------------------------------------
# T9-T12 run_records and its files, on toy work in a temporary directory
# ----------------------------------------------------------------------------
TOY_KEYS = (12, 3, 7, 0, 10, 5, 1, 11, 2, 9, 4, 8, 6)
TOY = {"mode": None, "folder": None, "calls": 0, "stop_after": None}


def toy_items(variant="A", keys=TOY_KEYS):
    """Items of the toy runs: ids '0:<k mod 3>:<k>', arguments (k, variant)."""
    return [(f"0:{k % 3}:{k}", (k, variant)) for k in keys]


def toy_work(args):
    """Toy work function: a deterministic record; item 7 raises. ``TOY['mode']``
    adds the disturbances the tests need; none of them changes a record."""
    k, variant = args
    TOY["calls"] += 1
    if TOY["stop_after"] is not None and TOY["calls"] > TOY["stop_after"]:
        raise KeyboardInterrupt
    if TOY["mode"] == "die" and k == 5:
        marker = TOY["folder"] / "die_once"
        if marker.exists():
            marker.unlink()
            os.kill(os.getpid(), signal.SIGKILL)
    if TOY["mode"] == "slow":
        (TOY["folder"] / "pids").mkdir(exist_ok=True)
        (TOY["folder"] / "pids" / str(os.getpid())).touch()
        time.sleep(0.4)
    if k == 7:
        raise ValueError("toy failure for item 7")
    return {"id": f"0:{k % 3}:{k}", "value": math.sqrt(k), "vector": [k, 0.1 * k],
            "variant": variant, "cpu_s": 0.5}


def quiet_run(*args, **kwargs):
    """``core.run_records`` with its log lines kept off the test output."""
    with contextlib.redirect_stdout(io.StringIO()):
        return core.run_records(*args, **kwargs)


def expect_error(kind, text, call):
    """True iff ``call()`` raises ``kind`` with ``text`` in its message."""
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            call()
    except kind as exc:
        return text in str(exc)
    return False


@contextlib.contextmanager
def scratch_results():
    """Point core.RESULTS and core.LOGS at a new temporary directory; restore them
    and delete the directory afterwards. Yields the directory."""
    folder = Path(tempfile.mkdtemp(prefix="evalcore_test_")).resolve()
    saved = (core.RESULTS, core.LOGS)
    core.RESULTS, core.LOGS = folder / "results", folder / "logs"
    TOY.update(mode=None, folder=folder, calls=0, stop_after=None)
    try:
        yield folder
    finally:
        core.RESULTS, core.LOGS = saved
        TOY.update(mode=None, folder=None, calls=0, stop_after=None)
        shutil.rmtree(folder, ignore_errors=True)


def gz_bytes(run):
    return (core.RESULTS / f"{run}.jsonl.gz").read_bytes()


def interrupted_run(run, after, **kwargs):
    """Start a one-worker toy run and interrupt it (KeyboardInterrupt raised by
    the work function) once ``after`` records are stored."""
    TOY.update(calls=0, stop_after=after)
    try:
        quiet_run(run, toy_items(), toy_work, 1, **kwargs)
        raise AssertionError("the run was not interrupted")
    except KeyboardInterrupt:
        pass
    finally:
        TOY.update(calls=0, stop_after=None)


def t9_run_records():
    notes = []
    ok = True
    with scratch_results():
        items = toy_items()
        warm = {"calls": 0, "work_calls_seen": None}

        def warmup():
            warm["calls"] += 1
            warm["work_calls_seen"] = TOY["calls"]

        one = quiet_run("w1", items, toy_work, 1, log_every=5, warmup=warmup)
        three = quiet_run("w3", items, toy_work, 3, log_every=5)
        ok &= gz_bytes("w1") == gz_bytes("w3") and one == three == core.load_records("w1")
        ok &= [rec["id"] for rec in one] == sorted((i for i, _ in items),
                                                   key=lambda i: tuple(map(int, i.split(":"))))
        failed = [rec for rec in one if rec["status"] == "FAILED"]
        ok &= len(failed) == 1 and failed[0]["id"] == "0:1:7"
        ok &= "toy failure" in failed[0]["error"] and "Traceback" in failed[0]["traceback"]
        ok &= sum(rec["status"] == "OK" for rec in one) == 12
        ok &= warm == {"calls": 1, "work_calls_seen": 0}
        notes.append(f"1 vs 3 workers byte-identical: {gz_bytes('w1') == gz_bytes('w3')} "
                     f"({len(gz_bytes('w1'))} bytes, 13 records, 1 FAILED); warmup ran once "
                     f"before any work: {warm['calls'] == 1}")

        runtime = core.read_json(core.RESULTS / "runtime_w3.json")
        ok &= (runtime["complete"] and runtime["ok"] == 12 and runtime["failed"] == 1
               and runtime["workers"] == 3 and runtime["workers_by_invocation"] == [3]
               and runtime["cpu_s_sum"] == 6.0 and runtime["cpu_s_missing"] == 0
               and runtime["worker_cpu_s"] >= 0 and runtime["worker_wall_s"] > 0
               and len(runtime["load_samples"]) == 2 and len(runtime["invocations"]) == 1
               and runtime["invocations"][0]["finished"]
               and runtime["invocations"][0]["new_records"] == 13
               and runtime["invocations"][0]["numpy"] == np.__version__)
        saved = core.read_json(core.RESULTS / "manifest_w3.json")
        hashed = list(saved["sha256"])
        ok &= (saved["complete"]
               and PREFIX + "evalcore.py" in hashed
               and PREFIX + "tests/test_evalcore.py" in hashed
               and [h for h in hashed if h.startswith(PREFIX)]
               == sorted(h for h in hashed if h.startswith(PREFIX))
               and {h for h in hashed if h.startswith(PREFIX)}
               == {PREFIX + p.relative_to(core.HERE).as_posix()
                   for p in core.HERE.rglob("*.py")}
               and "src/riscpool/region.py" in hashed
               and saved["items"] == 13 and len(saved["items_sha256"]) == 64
               and saved["workers"] == 3 and len(saved["invocations"]) == 1
               and saved["invocations"][0]["workers"] == 3
               and (saved["threadpools"] is None
                    or all(pool["num_threads"] == 1 for pool in saved["threadpools"])))
        ok &= not (core.RESULTS / "w1.jsonl.part").exists()
        log_text = (core.LOGS / "w3.log").read_text()
        ok &= log_text.count("\n") == 4 and "WARNING" not in log_text
        notes.append("manifest hashes evalcore.py and tests/test_evalcore.py, has "
                     "items digest, thread pools and invocations; runtime has measured "
                     "worker cpu / wall")

        # records without a top-level cpu_s: counted and warned, not silent
        def no_cpu(args):
            return {"id": f"c:{args[0]}", "arms": {"sharp": {"cpu_s": 0.5}}}

        quiet_run("nocpu", [("c:0", (0,)), ("c:1", (1,))], no_cpu, 1)
        runtime = core.read_json(core.RESULTS / "runtime_nocpu.json")
        ok &= (runtime["cpu_s_sum"] is None and runtime["cpu_s_missing"] == 2
               and runtime["worker_cpu_s"] >= 0
               and "WARNING: 2 OK record(s)" in (core.LOGS / "nocpu.log").read_text())
        notes.append("missing top-level cpu_s is counted and logged")

        # reserved 'status' key, NaN and infinities
        def odd(args):
            (kind,) = args
            record = {"id": f"x:{kind}", "c_v": 2.0, "arr": [1.0, 2.0]}
            if kind == 0:
                record["status"] = "fallback"
            if kind == 1:
                record["arms"] = {"sharp": {"lower": [0.1, float("nan")]}}
            if kind == 2:
                record["c_v"] = float("inf")
                record["arr"] = np.array([1.0, -np.inf])
            return record

        odd_records = quiet_run("odd", [(f"x:{k}", (k,)) for k in range(4)], odd, 2)
        by_id = {rec["id"]: rec for rec in odd_records}
        ok &= (by_id["x:0"]["status"] == "FAILED" and "reserved" in by_id["x:0"]["error"]
               and by_id["x:1"]["status"] == "FAILED"
               and "arms.sharp.lower[1]" in by_id["x:1"]["error"]
               and by_id["x:2"]["status"] == "OK" and by_id["x:2"]["c_v"] == math.inf
               and by_id["x:2"]["arr"] == [1.0, -math.inf]
               and by_id["x:3"]["status"] == "OK" and by_id["x:3"]["c_v"] == 2.0)
        ok &= core.load_records("odd") == odd_records
        ok &= sorted(rec["c_v"] for rec in odd_records if rec["status"] == "OK") == [2.0, math.inf]
        raw_line = [line for line in core._read_gz(core.RESULTS / "odd.jsonl.gz")
                    if line["id"] == "x:2"][0]
        ok &= raw_line["c_v"] == "infinity" and raw_line["arr"] == [1.0, "-infinity"]
        target = core.RESULTS / "numbers.json"
        core.write_json(target, {"a": [1.5, np.inf], "b": {"c": -np.inf}})
        ok &= core.read_json(target) == {"a": [1.5, math.inf], "b": {"c": -math.inf}}
        ok &= expect_error(ValueError, "b.c[1]",
                           lambda: core.write_json(target, {"b": {"c": [0.0, np.nan]}}))
        ok &= expect_error(ValueError, "NaN marker",
                           lambda: core.decode_json({"a": ["NaN_numerical_failure"]}))
        ok &= core.nan_paths({"a": np.array([[1.0, np.nan]]), "b": (np.float64("nan"),)}) == \
            ["a[0, 1]", "b[0]"]
        ok &= core.nan_paths({"a": [1.0, np.inf, "x", None, 3]}) == []
        notes.append("top-level 'status' and NaN give FAILED records; inf is stored as "
                     "'infinity' and decoded by load_records / read_json / the return value; "
                     "write_json refuses NaN")

        # sort keys
        def echo(args):
            return {"id": args[0], "cpu_s": 0.0}

        TOY["calls"] = 0
        ok &= expect_error(RuntimeError, "same sort key", lambda: core.run_records(
            "ties", [(i, (i,)) for i in ("5:1", "05:1", "5:2")], echo, 1))
        ok &= not (core.RESULTS / "manifest_ties.json").exists()
        ok &= expect_error(RuntimeError, "same sort key", lambda: core.run_records(
            "ties2", [(i, (i,)) for i in ("0:0", "0:3", "1:1")], echo, 1,
            sort_key=lambda rec: rec["id"].split(":")[0]))
        ordered = quiet_run("prefix", [(i, (i,)) for i in ("E10:0:0", "E2:0:0", "E1:0:0",
                                                           "4:0:10", "4:0:9", "x-1:0:0")],
                            echo, 2)
        ok &= [rec["id"] for rec in ordered] == ["4:0:9", "4:0:10", "E1:0:0", "E2:0:0",
                                                 "E10:0:0", "x-1:0:0"]
        notes.append("equal sort keys raise (default key: before any work); 'E2' sorts "
                     "before 'E10'")
    return ok, "; ".join(notes)


def t10_resume_and_safety():
    notes = []
    ok = True
    with scratch_results():
        items = toy_items()
        reference = quiet_run("clean", items, toy_work, 1)
        clean = gz_bytes("clean")
        extra = {"variant": "A"}

        def resume(items_now=items, extra_now=extra, workers=1):
            return lambda: core.run_records("resume", items_now, toy_work, workers,
                                          extra_manifest=extra_now, log_every=5)

        # --- an interrupted run keeps its books
        interrupted_run("resume", 4, extra_manifest=extra)
        part = core.RESULTS / "resume.jsonl.part"
        manifest_path = core.RESULTS / "manifest_resume.json"
        runtime = core.read_json(core.RESULTS / "runtime_resume.json")
        first = runtime["invocations"][0]
        ok &= (part.read_text().count("\n") == 4 and not runtime["complete"]
               and first["new_records"] == 4 and first["end_utc"] is not None
               and not first["finished"] and first["wall_s"] > 0
               and first["loadavg_end"] is not None)
        notes.append("interrupted invocation is recorded (records, wall, end time)")

        # --- a resume that is not the same run is refused, and names the field
        part_before = part.read_bytes()
        manifest_before = manifest_path.read_text()
        refused = {}
        refused["item arguments"] = expect_error(RuntimeError, "items_sha256",
                                                 resume(items_now=toy_items("B")))
        refused["extra"] = expect_error(RuntimeError, "extra (saved",
                                        resume(extra_now={"variant": "B"}))
        refused["item count"] = expect_error(RuntimeError, "items (saved '13', now '14')",
                                             resume(items_now=toy_items(keys=TOY_KEYS + (13,))))
        for module, label in ((np, "numpy"), (core.scipy, "scipy")):
            real = module.__version__
            module.__version__ = "9.9.9"
            try:
                refused[label + " version"] = expect_error(RuntimeError, label + " (saved",
                                                           resume())
            finally:
                module.__version__ = real
        ok &= manifest_path.read_text() == manifest_before
        code_name = PREFIX + "evalcore.py"
        for label, field, text in (("code digest", "sha256", f"sha256 of ['{code_name}']"),
                                   ("python version", "python", "python (saved"),
                                   ("cpu model", "cpu_model", "cpu_model (saved")):
            tampered = json.loads(manifest_before)
            if field == "sha256":
                tampered["sha256"][code_name] = "0" * 64
            else:
                tampered[field] = "something else"
            manifest_path.write_text(json.dumps(tampered))
            refused[label] = expect_error(RuntimeError, text, resume())
        manifest_path.write_text(manifest_before)
        ok &= all(refused.values()) and part.read_bytes() == part_before
        notes.append(f"resume refused for a change of: {', '.join(refused)} "
                     f"(all {all(refused.values())}); the .part file is untouched")

        # --- the honest resume, after a kill in the middle of a line
        with part.open("ab") as handle:
            handle.write(b'{"id": "0:0:9", "status": "O')
        resumed = quiet_run("resume", items, toy_work, 2, extra_manifest=extra, log_every=5)
        runtime = core.read_json(core.RESULTS / "runtime_resume.json")
        saved = core.read_json(manifest_path)
        second = runtime["invocations"][1]
        ok &= gz_bytes("resume") == clean and resumed == reference
        ok &= (len(runtime["invocations"]) == 2 and second["resumed_records"] == 4
               and second["new_records"] == 9 and second["finished"]
               and runtime["workers_by_invocation"] == [1, 2] and runtime["workers"] == 2
               and abs(runtime["wall_s"] - first["wall_s"] - second["wall_s"]) < 1e-9
               and runtime["wall_s"] > second["wall_s"]
               and saved["complete"] and saved["workers"] == 1
               and [inv["workers"] for inv in saved["invocations"]] == [1, 2])
        notes.append(f"resume after a truncated line byte-identical: "
                     f"{gz_bytes('resume') == clean}; wall time and workers of both "
                     "invocations are kept")

        # --- _read_part: the tail is cut, finished lines are not rewritten
        probe = core.RESULTS / "probe.jsonl.part"
        good = b'{"id": "a"}\n{"id": "b"}\n'
        tails_ok = True
        for tail_bytes in (b'{"id": "c"}', b'{"id": "c', b'{"id": "c\n', b""):
            probe.write_bytes(good + tail_bytes)
            tails_ok &= core._read_part(probe) == [{"id": "a"}, {"id": "b"}]
            tails_ok &= probe.read_bytes() == good
        probe.write_bytes(b'{"id": "a"}\n{"id": \n{"id": "b"}\n')
        tails_ok &= expect_error(RuntimeError, "line 2", lambda: core._read_part(probe))
        probe.write_bytes(b"")
        tails_ok &= core._read_part(probe) == []
        probe.unlink()
        ok &= tails_ok

        # --- files without a manifest, finished runs, supersede
        (core.RESULTS / "orphan.jsonl.part").write_bytes(good)
        ok &= expect_error(RuntimeError, "without a manifest",
                           lambda: core.run_records("orphan", items, toy_work, 1))
        ok &= expect_error(RuntimeError, "never overwritten",
                           lambda: core.run_records("clean", items, toy_work, 1))
        with contextlib.redirect_stdout(io.StringIO()):
            moved_to = core.supersede("clean", stamp="20260101T000000Z")
        ok &= (moved_to == core.RESULTS / "superseded" / "20260101T000000Z"
               and sorted(p.name for p in moved_to.iterdir()) ==
               ["clean.jsonl.gz", "manifest_clean.json", "runtime_clean.json"]
               and (moved_to / "clean.jsonl.gz").read_bytes() == clean
               and not (core.RESULTS / "manifest_clean.json").exists())
        ok &= quiet_run("clean", items, toy_work, 2) == reference and gz_bytes("clean") == clean
        ok &= expect_error(FileExistsError, "already holds",
                           lambda: core.supersede("clean", stamp="20260101T000000Z"))
        (core.RESULTS / "clean.jsonl.gz").unlink()          # only the result is moved away
        ok &= expect_error(RuntimeError, "marked complete",
                           lambda: core.run_records("clean", items, toy_work, 1))
        with contextlib.redirect_stdout(io.StringIO()):
            second_move = core.supersede("clean", stamp="20260101T000001Z")
        ok &= sorted(p.name for p in second_move.iterdir()) == ["manifest_clean.json",
                                                                "runtime_clean.json"]
        ok &= expect_error(FileNotFoundError, "nothing to supersede",
                           lambda: core.supersede("clean"))
        ok &= quiet_run("clean", items, toy_work, 1) == reference
        ok &= quiet_run("clean", items, toy_work, 1, overwrite=True) == reference
        notes.append("a finished run refuses to rerun, also when only its result file was "
                     "moved; supersede moves result, runtime and manifest together")

        # --- one process per run
        holder = os.open(core.RESULTS / "locked.lock", os.O_RDWR | os.O_CREAT, 0o644)
        fcntl.flock(holder, fcntl.LOCK_EX)
        locked = expect_error(RuntimeError, "another process",
                              lambda: core.run_records("locked", items, toy_work, 1))
        locked &= expect_error(RuntimeError, "another process", lambda: core.supersede("locked"))
        locked &= not (core.RESULTS / "manifest_locked.json").exists()
        os.close(holder)
        locked &= quiet_run("locked", items, toy_work, 1) == reference
        ok &= locked
        notes.append(f"a held run lock refuses a second start: {locked}")

        # --- a crash after the result file is written, before the books are closed
        real_write = core.write_json

        def crashing_write(path, obj):
            if Path(path).name == "runtime_crash.json" and obj.get("complete"):
                raise OSError("injected crash")
            real_write(path, obj)

        core.write_json = crashing_write
        try:
            crashed = expect_error(OSError, "injected crash",
                                   lambda: core.run_records("crash", items, toy_work, 2))
        finally:
            core.write_json = real_write
        crashed &= ((core.RESULTS / "crash.jsonl.gz").exists()
                    and not core.read_json(core.RESULTS / "manifest_crash.json")["complete"])
        TOY["calls"] = 0
        finished = quiet_run("crash", items, toy_work, 2)
        runtime = core.read_json(core.RESULTS / "runtime_crash.json")
        crashed &= (finished == reference and TOY["calls"] == 0 and gz_bytes("crash") == clean
                    and core.read_json(core.RESULTS / "manifest_crash.json")["complete"]
                    and runtime["complete"] and len(runtime["invocations"]) == 2
                    and runtime["invocations"][1]["new_records"] == 0
                    and runtime["invocations"][1]["resumed_records"] == 13)
        ok &= crashed
        notes.append(f"a crash between writing the result file and closing the books is "
                     f"finished by the next start without recomputing: {crashed}; "
                     f"_read_part tail handling: {tails_ok}")
    return ok, "; ".join(notes)


def start_child(folder, run, workers, mode):
    """Start this file again as ``--child``: a toy run in another process."""
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, str(Path(__file__).resolve()), "--child", str(folder), run,
               str(workers), mode]
    return subprocess.Popen(command, env=env, cwd=str(core.REPO), stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def child_main(arguments):
    """Body of the ``--child`` process: one toy ``run_records`` call."""
    folder, run, workers, mode = Path(arguments[0]), arguments[1], int(arguments[2]), arguments[3]
    core.RESULTS, core.LOGS = folder / "results", folder / "logs"
    TOY.update(mode=mode, folder=folder)
    core.run_records(run, toy_items(), toy_work, workers, log_every=5)


def process_gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def t11_processes():
    notes = []
    ok = True
    with scratch_results() as folder:
        items = toy_items()
        quiet_run("clean", items, toy_work, 1)
        clean = gz_bytes("clean")

        # --- a worker dies: the run must stop with an error, not wait for ever
        (folder / "die_once").touch()
        child = start_child(folder, "die", 2, "die")
        try:
            _, stderr = child.communicate(timeout=120)
            hung = False
        except subprocess.TimeoutExpired:
            child.kill()
            _, stderr = child.communicate()
            hung = True
        part = core.RESULTS / "die.jsonl.part"
        stored = part.read_text().count("\n") if part.exists() else -1
        died = (not hung and child.returncode != 0 and "a worker process died" in stderr
                and not (folder / "die_once").exists() and 0 <= stored < 13
                and not (core.RESULTS / "die.jsonl.gz").exists())
        runtime = core.read_json(core.RESULTS / "runtime_die.json")
        died &= (runtime["invocations"][0]["end_utc"] is not None
                 and runtime["invocations"][0]["new_records"] == stored)
        quiet_run("die", items, toy_work, 2, log_every=5)
        died &= gz_bytes("die") == clean
        ok &= died
        notes.append(f"killed worker: the run stops with an error (exit code "
                     f"{child.returncode}, {stored}/13 records kept, hung: {hung}) and the "
                     f"resumed result is byte-identical: {died}")

        # --- the parent is killed: no orphan workers, the lock is free, resume works
        child = start_child(folder, "slow", 2, "slow")
        part = core.RESULTS / "slow.jsonl.part"
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline and child.poll() is None:
            if part.exists() and part.read_text().count("\n") >= 2:
                break
            time.sleep(0.05)
        running = child.poll() is None
        second_refused = expect_error(RuntimeError, "another process",
                                      lambda: core.run_records("slow", items, toy_work, 1))
        workers = [int(path.name) for path in (folder / "pids").iterdir()]
        child.send_signal(signal.SIGKILL)
        child.communicate()
        deadline = time.monotonic() + 10
        while time.monotonic() < deadline and not all(process_gone(pid) for pid in workers):
            time.sleep(0.05)
        orphans = [pid for pid in workers if not process_gone(pid)]
        for pid in orphans:
            os.kill(pid, signal.SIGKILL)
        stored = part.read_text().count("\n")
        quiet_run("slow", items, toy_work, 2, log_every=5)
        killed = (running and second_refused and len(workers) == 2 and orphans == []
                  and 2 <= stored < 13 and gz_bytes("slow") == clean)
        ok &= killed
        notes.append(f"killed parent: a second start was refused while it ran: "
                     f"{second_refused}; its {len(workers)} workers were gone afterwards "
                     f"(orphans {orphans}); resume from {stored}/13 records "
                     f"byte-identical: {killed}")
    return ok, "; ".join(notes)


def t12_manifest_inputs():
    # input files: relative to the directory of evalcore.py, wherever the cwd is
    outside = Path(tempfile.gettempdir()).resolve() / "evalcore_test_outside.json"
    before = os.getcwd()
    os.chdir("/")
    try:
        made = core.manifest("m", {"input_files": ["evalcore.py",
                                                   core.HERE / "analysis_common.py"],
                                   "note": 1})
        ok = (made["extra"] == {"input_files": [PREFIX + "evalcore.py",
                                                PREFIX + "analysis_common.py"],
                                "note": 1}
              and made["sha256"][PREFIX + "evalcore.py"]
              == core.sha256_file(core.HERE / "evalcore.py"))
        ok &= expect_error(ValueError, "outside the repository",
                           lambda: core.manifest("m", {"input_files": [outside]}))
        ok &= expect_error(FileNotFoundError, "does not exist", lambda: core.manifest(
            "m", {"input_files": ["results/does_not_exist.json"]}))
    finally:
        os.chdir(before)
    return ok, (f"input_files resolve against the directory of evalcore.py and enter the "
                f"sha256 block; outside or missing paths raise clearly: {ok}")


TESTS = [("T0 environment, constants, starts_for, import guards", t0_environment),
         ("T1 observation / system reproduce stored z and truth; copies", t1_observation),
         ("T2 panel arms and score() reproduce stored records", t2_panel_arms),
         ("T3 region rules", t3_region_rules),
         ("T4 optimizer copy == constrained_extrema; local3 == arm_profile", t4_optimizer_copy),
         ("T5 ball bounds nested; distinct starts; argmax re-evaluation; random stream", t5_ball_bounds),
         ("T6 witness starts and shrink rule", t6_witness),
         ("T7 plugin interval and sharp_cal", t7_plugin_and_sharp_cal),
         ("T8 responses_batch vs solve_shift; batch independence; errors", t8_responses_batch),
         ("T9 run_records: workers, records, JSON encoding, sort keys", t9_run_records),
         ("T10 run_records: resume check, lock, supersede, crash recovery",
          t10_resume_and_safety),
         ("T11 run_records: killed worker, killed parent", t11_processes),
         ("T12 manifest input files", t12_manifest_inputs)]


def main():
    if sys.argv[1:2] == ["--child"]:
        child_main(sys.argv[2:])
        return
    selected = sys.argv[1:]
    failures = 0
    total_cpu = time.process_time()
    for name, test in TESTS:
        if selected and name.split()[0] not in selected:
            continue
        cpu = time.process_time()
        try:
            ok, message = test()
        except Exception as exc:                 # a crash is a failure, not an abort
            import traceback
            ok, message = False, f"raised {exc!r}\n{traceback.format_exc()}"
        failures += int(not ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}  [{time.process_time() - cpu:.1f} s cpu]\n"
              f"      {message}", flush=True)
    print(f"{'ALL PASS' if failures == 0 else str(failures) + ' FAILED'}  "
          f"(total {time.process_time() - total_cpu:.1f} s cpu in this process)")
    sys.exit(1 if failures else 0)


def _check(test):
    ok, message = test()
    assert ok, message


# pytest entry points: one per check of TESTS.
def test_t0_environment():
    _check(t0_environment)


def test_t1_observation():
    _check(t1_observation)


def test_t2_panel_arms():
    _check(t2_panel_arms)


def test_t3_region_rules():
    _check(t3_region_rules)


def test_t4_optimizer_copy():
    _check(t4_optimizer_copy)


def test_t5_ball_bounds():
    _check(t5_ball_bounds)


def test_t6_witness():
    _check(t6_witness)


def test_t7_plugin_and_sharp_cal():
    _check(t7_plugin_and_sharp_cal)


def test_t8_responses_batch():
    _check(t8_responses_batch)


def test_t9_run_records():
    _check(t9_run_records)


def test_t10_resume_and_safety():
    _check(t10_resume_and_safety)


def test_t11_processes():
    _check(t11_processes)


def test_t12_manifest_inputs():
    _check(t12_manifest_inputs)


if __name__ == "__main__":
    main()
