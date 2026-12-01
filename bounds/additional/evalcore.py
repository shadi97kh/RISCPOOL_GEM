"""Shared core of the analyses in this directory.

Every script here starts with

    import sys
    sys.dont_write_bytecode = True
    sys.path.insert(0, <this directory>)
    import evalcore as core        # before numpy

so that no ``__pycache__`` is written and the thread limits are in place
before any BLAS is loaded. The import raises if ``sys.dont_write_bytecode`` is
not already True (Python has then just written this module's own .pyc, which
is removed again), if numpy was imported first without the thread variables
exported as 1, or if a loaded BLAS / OpenMP pool has more than one thread.

The module only reads the repository. It calls, unchanged, the library
(riscpool.identification / identification_reporting / region), the functions
constrained_extrema / physical / wilson of bounds/experiments.py, and rng /
fixture / metric / region_report of bounds/region/run_region.py. Nothing is
written at import time; RESULTS and LOGS are created by the writers on demand.

Conventions used by every function here
---------------------------------------
* ``sys`` is the dict returned by ``system(cell, fi)``. ``system``,
  ``cell_config`` and ``region_rules`` hand out a fresh copy on every call
  (new dicts and lists around shared read-only arrays), so nothing a caller
  does to its copy can reach a later call.
* ``ab`` is the scale interval actually used, in ABSOLUTE mass units
  (``np.array(scale) * S``); ``scale`` is the same interval in a/S units.
  They are passed separately from ``sys`` because the fixed-scale and endpoint
  experiments override the cell's interval.
* Error vectors ``e`` use the CODE sign convention ``q = expit(z + sigma * e)``,
  the opposite sign to the paper's.
* ``side`` is 0 for the lower endpoint and 1 for the upper endpoint;
  ``target`` is a coordinate index (0 or n - 1 on the panel).
* A "report" is a dict with ``status`` ('interval' or 'fallback') and
  ``targets`` = list of ``{'target_index', 'lower', 'upper'}`` in the order of
  ``sys['ids']``; it can be passed to ``score``.

JSON encoding of non-finite numbers (``json_safe``, ``allow_nan=False``)
---------------------------------------------------------------------
``identification.json_safe`` writes +inf as the string ``'infinity'``, -inf as
``'-infinity'`` and NaN as ``'NaN_numerical_failure'``. Here

* a NaN anywhere in a record makes ``run_records`` store a FAILED record, and
  ``write_json`` raises on a NaN (``nan_paths`` finds them);
* +/-inf are stored as those strings, and ``load_records``, ``read_json`` and
  the list returned by ``run_records`` turn them back into ``float('inf')`` /
  ``float('-inf')`` (``decode_json``). Always read result files through these
  functions, never with a bare ``json.load``. A text field must not be exactly
  one of the three reserved strings.

Public API (see each docstring)
-------------------------------
Panel:      cell_config, system, scaled_ab, observation, true_error, starts_for,
            vector_id, ball_cutoff, R_ball, warm_caches
Scoring:    score, make_report, timed
Panel arms: arm_conservative, arm_sharp, arm_region, arm_profile
Region:     gauge_parts, gauge_values, count_in_box, region_rules, in_region,
            in_rectangle, in_ball
Rectangle:  plugin_interval, arm_sharp_cal
0.95 ball:  ring_schedule, ball_outer, slsqp_extremum, standard_t0, start_t0,
            witness_start, random_starts, feasible_value, ball_inner
Batches:    responses_batch
JSON:       write_json, read_json, decode_json, nan_paths
Runs:       sha256_file, manifest, run_records, load_records, supersede,
            default_sort_key, one_thread_check
"""
import os
import sys

# --- (0) environment --------------------------------------------------------
# The thread limits must be set before numpy (and its BLAS) is first imported.
_THREAD_VARS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "NUMEXPR_NUM_THREADS")
_BLAS_VARS_NOT_ONE = [name for name in _THREAD_VARS[:3]
                      if os.environ.get(name) != "1"]
if "numpy" in sys.modules and _BLAS_VARS_NOT_ONE:
    raise RuntimeError(
        "evalcore must be imported before numpy (or the variables "
        f"{_BLAS_VARS_NOT_ONE} must be exported as 1): numpy is already loaded "
        "and its thread pools can no longer be limited from here")
for _name in _THREAD_VARS:
    os.environ[_name] = "1"

from pathlib import Path

if not sys.dont_write_bytecode:
    # Python wrote this module's .pyc before running this line. Remove it (and
    # the __pycache__ directory if that leaves it empty) and refuse the import.
    import importlib.util
    _own_cache = Path(importlib.util.cache_from_source(__file__))
    try:
        _own_cache.unlink()
        _own_cache.parent.rmdir()
    except OSError:
        pass
    raise RuntimeError(
        "set sys.dont_write_bytecode = True before importing evalcore, or run "
        "python with PYTHONDONTWRITEBYTECODE=1")

HERE = Path(__file__).resolve().parent          # .../bounds/additional
REPO = HERE.parents[1]                          # repository root
RESULTS = HERE / "results"                      # created on demand by writers
LOGS = HERE / "logs"                            # created on demand by writers
sys.path[:0] = [str(REPO / "src"), str(REPO / "bounds"),
                str(REPO / "bounds" / "region")]

import concurrent.futures
import copy
import ctypes
import fcntl
import functools
import gzip
import hashlib
import json
import math
import multiprocessing
import platform
import re
import signal
import time
import traceback

import numpy as np
import scipy
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import binom, chi2, norm

from riscpool import identification as I
from riscpool import identification_reporting as R
from riscpool import region as G
from experiments import constrained_extrema, physical, wilson
import run_region as _run_region
from run_region import C, rng, fixture, metric, region_report

# --- constants --------------------------------------------------------------
TAU, RHO = 0.6, 0.7                        # the region shape used in the paper
assert (_run_region.TAU, _run_region.RHO) == (TAU, RHO)
ALPHA = C["alpha"]                         # 0.05
THRESHOLDS = C["thresholds"]               # [0.25, 0.5, 0.75]
CUT_PROFILE = float(chi2.ppf(.975, 1))     # the paper's profile cutoff, 5.0239
assert ALPHA == 0.05 and 1.0 - ALPHA == 0.95

# Seed keys (the first key after the panel seed; rng is run_region.rng).
KEY_FIXTURE = 10          # rng(10, family, fi)        the systems of the panel
KEY_PANEL = 30            # rng(30, family, fi, rep)   the panel observations
KEY_EXTRA = 70            # rng(70, cell, fi, rep)     further observations, disjoint
KEY_EXTRA_FIXED = 71      # rng(71, 4, fi, rep)        from the panel (not used here)
KEY_PILOT = 72            # rng(72, cell, fi, rep)     pilot runs and the tests
KEY_INNER = 73            # rng(73, cell, fi, rep, target, side)  inner starts
KEY_INNER_FIXED = 76      # rng(76, 4, fi, rep, target, side)     inner, fixed scale

# Region calibration draws: the defaults of G.calibrate.
CAL_M = 200_000
CAL_SEED = 7
CAL_K = 2
DKW_ETA = 1e-4
RULES = ("plugin", "marg", "exact", "dkw", "dkwu")
assert G.calibrate.__defaults__[3:5] == (CAL_M, CAL_SEED)

# Inner value of the 0.95 ball (``ball_inner``).
N_RANDOM_STARTS = 20
AXIS_FRACTION = 0.999
WITNESS_GRID = 2001
WITNESS_BISECTIONS = 60
FEASIBLE_SHRINK = 1e-12


# =============================================================================
# (1) Panel helpers
# =============================================================================
def cell_config(cell):
    """Return a copy of the panel.json dict of ``cell`` (0-5): keys n, family,
    dominant, center, perturb, sigma, ab (the a/S interval). It is a deep copy,
    so changing it does not change the configuration the library reads."""
    return copy.deepcopy(C["cells"][cell])


def vector_id(cell, fi, rep):
    """Record id 'cell:fi:rep' of an observation vector."""
    return f"{cell}:{fi}:{rep}"


def system(cell, fi):
    """Fixture (system) ``fi`` (0-4) of panel cell ``cell``.

    Built once per process with ``run_region.fixture(n, family, fi, dominant,
    center, perturb)`` (seed ``rng(10, family, fi)``). Every call returns a new
    dict with new ``ids`` and ``scale`` lists and a new ``f`` dict; the arrays
    are shared between calls and flagged non-writeable. A caller may therefore
    change its own copy without affecting any later call:

      cell, fi   the arguments
      n          number of coordinates
      family     the cell's family (cells 0/1 and 3/4 share it)
      sigma      float noise SD on the logit scale
      x, xp      pre- and post-intervention abundances, shape (n,)
      q          true source fractions, shape (n,)
      truth_all  true response of every coordinate, shape (n,)
      ids        requested targets, the list [0, n - 1]
      truth      truth_all[ids], np array of shape (2,)
      S          x.sum() (12 up to rounding; the true scale is a = 1.2)
      scale      the cell's a/S interval [lo, hi] (list of two floats)
      ab         np.array(scale) * S, the interval in absolute units
      f          the raw fixture dict (x, xp, q, a, beta, f0, K, M, truth, ...)
    """
    cached = _system_cached(cell, fi)
    fresh = dict(cached)
    fresh["ids"] = list(cached["ids"])
    fresh["scale"] = list(cached["scale"])
    fresh["f"] = dict(cached["f"])
    return fresh


@functools.lru_cache(maxsize=None)
def _system_cached(cell, fi):
    """The per-process master copy behind ``system``; never handed out."""
    d = cell_config(cell)
    f = fixture(d["n"], d["family"], fi, d["dominant"], d["center"], d["perturb"])
    for value in f.values():
        if isinstance(value, np.ndarray):
            value.setflags(write=False)
    n = d["n"]
    ids = [0, n - 1]
    truth = f["truth"][ids]
    truth.setflags(write=False)
    S = f["x"].sum()
    scale = [float(d["ab"][0]), float(d["ab"][1])]
    ab = np.array(d["ab"]) * S
    ab.setflags(write=False)
    return dict(cell=cell, fi=fi, n=n, family=d["family"], sigma=float(d["sigma"]),
                x=f["x"], xp=f["xp"], q=f["q"], truth_all=f["truth"], ids=ids,
                truth=truth, S=S, scale=scale, ab=ab, f=f)


def scaled_ab(sys, scale):
    """Absolute scale interval ``np.array(scale) * S`` for an a/S interval
    ``scale`` = [lo, hi], computed as run_region.py / run_scale.py do. Used for
    the fixed-scale test ([0.1, 0.1])."""
    return np.array([scale[0], scale[1]]) * sys["S"]


def observation(cell, fi, rep, key):
    """Observation vector z (np array, shape (n,)).

    ``key`` is required (there is no default, so that a pilot run cannot land
    on the panel vectors by omission) and must be one of KEY_PANEL (30),
    KEY_EXTRA (70), KEY_EXTRA_FIXED (71), KEY_PILOT (72).
    ``z = logit(q) + g.normal(size=n) * sigma`` with ``g = rng(30, family, fi,
    rep)`` for ``key == 30`` (the seeds of the matched panel; reproduces its
    observation vectors bit for bit) and ``g = rng(key, cell, fi, rep)`` for
    the other keys (the stream is keyed by the CELL, not the family).
    """
    if key not in (KEY_PANEL, KEY_EXTRA, KEY_EXTRA_FIXED, KEY_PILOT):
        raise ValueError(f"observation: key {key!r} is not an observation key "
                         "(30, 70, 71, 72)")
    d = cell_config(cell)
    s = _system_cached(cell, fi)
    if key == KEY_PANEL:
        g = rng(KEY_PANEL, d["family"], fi, rep)
    else:
        g = rng(key, cell, fi, rep)
    return logit(s["q"]) + g.normal(size=s["n"]) * s["sigma"]


def true_error(sys, z):
    """True standardized error in the code sign convention,
    ``e_true = (logit(q) - z) / sigma``, so that ``q = expit(z + sigma * e_true)``.
    Used for realized source coverage."""
    return (logit(sys["q"]) - z) / sys["sigma"]


def starts_for(scale):
    """The profile method's three start scales in a/S units,
    ``[lo, sqrt(lo * hi), hi]``.

    Computed as ``math.sqrt(lo * hi)`` (run_scale.py's form). run_region.py
    writes ``math.sqrt(np.prod(scale))``; both give the same float for the
    intervals [1e-4, 100], [0.01, 1], [0.1, 0.1], [0.1, 100] and [1e-4, 0.1];
    the tests check this.
    """
    lo, hi = scale[0], scale[1]
    return [lo, math.sqrt(lo * hi), hi]


def ball_cutoff(n):
    """chi2_n(0.95): the squared radius of the 0.95 Gaussian ball, the cutoff
    passed to the optimizer for the ball."""
    return float(chi2.ppf(0.95, n))


def R_ball(n):
    """R_n = sqrt(chi2_n(0.95)), the radius of the 0.95 ball: 2.7955, 4.5854,
    6.6161 for n = 3, 12, 30."""
    return math.sqrt(chi2.ppf(0.95, n))


# =============================================================================
# (2) Scoring
# =============================================================================
def score(name, report, truth, elapsed=0.0, cpu=0.0):
    """Score one report against the truth of the requested targets.

    Returns exactly ``run_region.metric(name, report, truth, elapsed)`` (keys
    method, status, lower, upper, joint_covered, marginal_coverage, width,
    width_nonempty, abstention, false_decisions, decision_count, elapsed_s)
    plus

      cpu_s        the ``cpu`` argument
      decisions    the 6 labels 'above' / 'below' / 'undetermined' of
                   ``R.threshold_decisions(report, THRESHOLDS)``, targets outer,
                   thresholds inner
      false_flags  6 bools: 'above' with truth < t, or 'below' with truth >= t
    """
    truth = np.asarray(truth)
    out = metric(name, report, truth, elapsed)
    decisions = R.threshold_decisions(report, THRESHOLDS)
    position = {row["target_index"]: j for j, row in enumerate(report["targets"])}
    labels = []
    flags = []
    for d in decisions:
        y = truth[position[d["target_index"]]]
        label = d["decision"]
        labels.append(label)
        flags.append(bool((label == "above" and y < d["threshold"]) or
                          (label == "below" and y >= d["threshold"])))
    assert sum(flags) == out["false_decisions"]
    out["cpu_s"] = cpu
    out["decisions"] = labels
    out["false_flags"] = flags
    return out


def make_report(ids, lowers, uppers):
    """Report dict for an arm that produces plain endpoints:
    ``{'status': 'interval', 'targets': [{'target_index', 'lower', 'upper'}]}``
    with one row per entry of ``ids`` (same order as lowers / uppers)."""
    rows = [dict(target_index=int(i), lower=float(lo), upper=float(hi))
            for i, lo, hi in zip(ids, lowers, uppers)]
    return dict(status="interval", targets=rows)


def timed(fn):
    """Call ``fn()`` and return ``(result, wall_seconds, cpu_seconds)`` measured
    with time.perf_counter and time.process_time."""
    wall = time.perf_counter()
    cpu = time.process_time()
    result = fn()
    return result, time.perf_counter() - wall, time.process_time() - cpu


# =============================================================================
# (3) The four arms of the matched panel: the calls of run_region.py, unchanged
# =============================================================================
def arm_conservative(z, sys, ab):
    """Conservative propagation:
    ``R.report_response(z, sigma, x, xp, ab, targets=ids, method='conservative')``.
    Returns its report (fallback [0, 1] on InfeasibleRegion / NumericalFailure)."""
    return R.report_response(z, sys["sigma"], sys["x"], sys["xp"], ab,
                             targets=sys["ids"], method="conservative")


def arm_sharp(z, sys, ab):
    """Sharp bounds on the Bonferroni rectangle:
    ``R.report_response(z, sigma, x, xp, ab, targets=ids, method='sharp')``.
    Returns its report (fallback [0, 1] on InfeasibleRegion / NumericalFailure)."""
    return R.report_response(z, sys["sigma"], sys["x"], sys["xp"], ab,
                             targets=sys["ids"], method="sharp")


def arm_region(z, sys, ab, box):
    """Jointly calibrated region with constants ``box = (zT, zO, R)``:
    ``run_region.region_report(z, sigma, x, xp, ab, ids, box)``, i.e.
    ``G.response_bounds_region`` with the default grid and the fallback [0, 1]
    on InfeasibleRegion / NumericalFailure. ``box`` comes from ``region_rules``
    or from another calibration. The report rows also carry r_lower, r_upper."""
    return region_report(z, sys["sigma"], sys["x"], sys["xp"], ab, sys["ids"], box)


def arm_profile(z, sys, ab, scale, cutoff):
    """Local profile method with likelihood cutoff ``cutoff`` (``cutoff = 0.0``
    is allowed).

    Reproduces the profile arm of run_region.py: for each target
    ``constrained_extrema(z, sigma, x, xp, ab, i, starts_for(scale),
    cutoff=cutoff, maxiter=C['maxiter'], ftol=C['ftol'])``; the report is the
    interval of the accepted optimizer endpoints if every target has both
    endpoints and ``lower <= upper + 1e-8``, else
    ``R.fallback(ids, 'missing local optimizer endpoint')``.

    Returns ``(report, diag)`` with ``diag = {'failed_starts': number of the 12
    fits not accepted, 'starts': 12, 'cutoff': cutoff}``.
    """
    ids = sys["ids"]
    starts = starts_for(scale)
    fits = [constrained_extrema(z, sys["sigma"], sys["x"], sys["xp"], ab, i, starts,
                                cutoff=cutoff, maxiter=C["maxiter"], ftol=C["ftol"])
            for i in ids]
    report = _profile_glue(ids, [v["lower"] for v in fits], [v["upper"] for v in fits])
    diag = dict(failed_starts=sum(not a["success"] for v in fits for a in v["fits"]),
                starts=sum(len(v["fits"]) for v in fits),
                cutoff=cutoff)
    return report, diag


def _profile_glue(ids, lowers, uppers):
    """run_region.py's rule turning optimizer endpoints (None = no accepted
    start) into a report: interval if all present and ordered within 1e-8,
    else the fallback."""
    good = all(lo is not None and hi is not None and lo <= hi + 1e-8
               for lo, hi in zip(lowers, uppers))
    if not good:
        return R.fallback(ids, "missing local optimizer endpoint")
    return dict(status="interval",
                targets=[dict(target_index=i, lower=lo, upper=hi)
                         for i, lo, hi in zip(ids, lowers, uppers)])


# =============================================================================
# (4) Region calibration rules
# =============================================================================
def gauge_parts(abs_e, k=CAL_K):
    """The three statistics ``G.calibrate`` forms from a matrix ``abs_e`` of
    absolute standardized errors, shape (m, n), the first ``k`` columns being
    the targets: ``mT = max_{i<k} |e_i|``, ``mO = max_{j>=k} |e_j|`` (zeros if
    n == k) and ``nr = ||e||_2``. Returns ``(mT, mO, nr)``, each of shape (m,)."""
    m, n = abs_e.shape
    mT = abs_e[:, :k].max(axis=1)
    mO = abs_e[:, k:].max(axis=1) if n > k else np.zeros(m)
    nr = np.sqrt((abs_e ** 2).sum(axis=1))
    return mT, mO, nr


def gauge_values(mT, mO, nr, n):
    """The region gauge, from ``gauge_parts``:
    ``nu = max(mT / (tau z0), mO / z0, nr / (rho R0))`` with
    ``z0 = norm.isf(alpha / 2)`` and ``R0 = sqrt(chi2_n(1 - alpha))``. A draw is
    inside the region with multiplier kappa iff nu <= kappa (in real
    arithmetic)."""
    z0 = float(norm.isf(ALPHA / 2.0))
    R0 = math.sqrt(chi2.ppf(1.0 - ALPHA, n))
    return np.maximum(np.maximum(mT / (TAU * z0), mO / z0), nr / (RHO * R0))


def count_in_box(mT, mO, nr, box):
    """Number of draws inside ``box = (zT, zO, R)``, with the same three
    inequalities ``G.calibrate`` uses: mT <= zT, mO <= zO, nr <= R."""
    zT, zO, Rr = box
    return int(np.sum((mT <= zT) & (mO <= zO) & (nr <= Rr)))


def _box_of(kappa, z0, R0):
    """(zT, zO, R) = kappa (tau z0, z0, rho R0), evaluated as G.calibrate does."""
    return (kappa * TAU * z0, kappa * z0, kappa * RHO * R0)


def region_rules(n):
    """Region constants for five calibration rules.

    Computed once per process (the first call for an ``n`` costs 0.3-0.8 s of
    CPU; call ``warm_caches`` in the parent before timing anything). Every
    call returns new dicts, so a caller cannot change what later calls see.
    Returns ``rule -> dict`` for the rules in ``RULES`` =
    ('plugin', 'marg', 'exact', 'dkw', 'dkwu'), each with

      box              (zT, zO, R), to be passed to ``arm_region``
      j                the order statistic (plugin: 190000, nominal)
      kappa            the multiplier (plugin: zO / z0)
      in_sample_count  seed-7 calibration draws inside ``box`` (of m = 200000)
      order_statistic  the j-th smallest gauge value of the seed-7 draws
      nextafter_steps  how many times kappa was raised by np.nextafter
                       (plugin: 0)
      eps, eta, m      DKW half-width sqrt(log(1/eta)/(2m)), 1e-4, 200000

    'plugin' is exactly ``G.calibrate(n, 2, ALPHA, tau=TAU, rho=RHO)``, the
    plug-in calibration of the library. The other rules rebuild the gauge from
    ``abs(default_rng(7).standard_normal((200000, n)))`` with k = 2 and take the
    j-th order statistic directly, with
      marg   j = ceil(0.95 (m + 1))                     = 190001
      exact  smallest j with P(Bin(m, 0.95) >= j) <= eta = 190362
      dkw    j = 190000 + ceil(m eps)                   = 190960
      dkwu   j = ceil(m (0.95 / (1 - eta) + eps))       = 190979
    For each of them kappa is raised by np.nextafter until the in-sample count
    is at least j. Asserts: the j values above, and that the rebuilt gauge's
    190000th order statistic is within 1e-13 of zO / z0 of the plug-in box.
    """
    return {rule: dict(values) for rule, values in _region_rules_cached(n).items()}


@functools.lru_cache(maxsize=None)
def _region_rules_cached(n):
    """The per-process master copy behind ``region_rules``; never handed out."""
    m = CAL_M
    eta = DKW_ETA
    z0 = float(norm.isf(ALPHA / 2.0))
    R0 = math.sqrt(chi2.ppf(1.0 - ALPHA, n))
    plugin_box = G.calibrate(n, CAL_K, ALPHA, tau=TAU, rho=RHO)

    abs_e = np.abs(np.random.default_rng(CAL_SEED).standard_normal((m, n)))
    mT, mO, nr = gauge_parts(abs_e, CAL_K)
    del abs_e
    nu = gauge_values(mT, mO, nr, n)

    eps = math.sqrt(math.log(1.0 / eta) / (2.0 * m))
    j_nominal = -((-19 * m) // 20)                      # ceil(0.95 m) in integers
    j_marg = -((-19 * (m + 1)) // 20)                   # ceil(0.95 (m + 1))
    j_exact = _smallest_binomial_j(m, 0.95, eta)
    j_dkw = j_nominal + math.ceil(m * eps)
    j_dkwu = math.ceil(m * (0.95 / (1.0 - eta) + eps))
    assert (j_nominal, j_marg, j_exact, j_dkw, j_dkwu) == \
        (190000, 190001, 190362, 190960, 190979)
    j_of = dict(marg=j_marg, exact=j_exact, dkw=j_dkw, dkwu=j_dkwu)

    wanted = sorted({j_nominal, j_marg, j_exact, j_dkw, j_dkwu})
    part = np.partition(nu, [j - 1 for j in wanted])
    order_stat = {j: float(part[j - 1]) for j in wanted}
    assert abs(order_stat[j_nominal] - plugin_box[1] / z0) <= 1e-13

    common = dict(eps=eps, eta=eta, m=m)
    rules = {}
    rules["plugin"] = dict(box=tuple(float(v) for v in plugin_box), j=j_nominal,
                           kappa=plugin_box[1] / z0,
                           in_sample_count=count_in_box(mT, mO, nr, plugin_box),
                           order_statistic=order_stat[j_nominal],
                           nextafter_steps=0, **common)
    for rule in ("marg", "exact", "dkw", "dkwu"):
        j = j_of[rule]
        kappa = order_stat[j]
        steps = 0
        count = count_in_box(mT, mO, nr, _box_of(kappa, z0, R0))
        while count < j:
            kappa = float(np.nextafter(kappa, np.inf))
            steps += 1
            count = count_in_box(mT, mO, nr, _box_of(kappa, z0, R0))
            if steps > 64:
                raise RuntimeError(f"rule {rule}, n={n}: in-sample count stays below j")
        rules[rule] = dict(box=_box_of(kappa, z0, R0), j=j, kappa=kappa,
                           in_sample_count=count, order_statistic=order_stat[j],
                           nextafter_steps=steps, **common)
    return rules


def warm_caches(cells=range(6), fixtures=range(5)):
    """Build every per-process cache once: the systems of ``cells`` x
    ``fixtures`` and ``region_rules(n)`` of their n. Fixtures and calibration
    constants must be computed before anything is timed: call this in the
    parent before ``run_records`` (or pass it as ``warmup=``); forked workers
    inherit the caches. Returns the sorted list of n."""
    sizes = set()
    for cell in cells:
        for fi in fixtures:
            sizes.add(_system_cached(cell, fi)["n"])
    for n in sorted(sizes):
        _region_rules_cached(n)
    return sorted(sizes)


def _smallest_binomial_j(m, p, eta):
    """Smallest integer j with P(Bin(m, p) >= j) = binom.sf(j - 1, m, p) <= eta,
    found by bisection on j (the tail is non-increasing in j) and verified."""
    lo, hi = 0, m + 1            # tail(lo) = 1 > eta ; tail(m + 1) = 0 <= eta
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if binom.sf(mid - 1, m, p) <= eta:
            hi = mid
        else:
            lo = mid
    assert binom.sf(hi - 1, m, p) <= eta < binom.sf(hi - 2, m, p)
    return hi


def in_region(e, ids, box):
    """True iff the error vector ``e`` lies in the region with constants
    ``box = (zT, zO, R)`` and target set ``ids``: |e_i| <= zT for i in ids,
    |e_j| <= zO otherwise, ||e||_2 <= R. Used for realized source coverage;
    the set is symmetric, so the sign convention of e does not matter."""
    zT, zO, Rr = box
    a = np.abs(np.asarray(e, float))
    is_target = np.zeros(len(a), bool)
    is_target[list(ids)] = True
    return bool(np.all(a[is_target] <= zT) and np.all(a[~is_target] <= zO)
                and np.sqrt((a ** 2).sum()) <= Rr)


def in_rectangle(e, n):
    """True iff ``e`` lies in the Bonferroni rectangle of the conservative and
    sharp methods: every |e_j| <= norm.isf(ALPHA / (2 n))."""
    crit = norm.isf(ALPHA / (2 * n))
    return bool(np.all(np.abs(np.asarray(e, float)) <= crit))


def in_ball(e, radius):
    """True iff ||e||_2 <= radius (0.95 ball: radius = R_ball(n); profile with
    cutoff c: radius = sqrt(c))."""
    e = np.asarray(e, float)
    return bool(np.sqrt((e ** 2).sum()) <= radius)


# =============================================================================
# (5) c = 0 interval and sharp rectangle with a chosen half-width
# =============================================================================
def plugin_interval(z, sys, ab):
    """The interval with no source uncertainty (c = 0).

    For each target i the minimum and maximum of
    ``I.solve_shift(expit(z), x, xp, a)['response'][i]`` over a in
    {ab[0], ab[1]} (a single solve when ab[0] == ab[1]). No output guard is
    added. Returns a report (status 'interval').

    There is no fallback: an exception of ``solve_shift`` (InvalidInput,
    InfeasibleRegion, NumericalFailure) propagates, so the calling arm is
    FAILED for that vector. This is deliberate. The c = 0 interval is not an
    outer bound, and the fallback [0, 1] is reserved for outer-bound reports
    and for profile reports with a missing endpoint."""
    q = expit(z)
    scales = [float(ab[0])] if ab[0] == ab[1] else [float(ab[0]), float(ab[1])]
    responses = [I.solve_shift(q, sys["x"], sys["xp"], a)["response"] for a in scales]
    ids = sys["ids"]
    lowers = [min(resp[i] for resp in responses) for i in ids]
    uppers = [max(resp[i] for resp in responses) for i in ids]
    return make_report(ids, lowers, uppers)


def arm_sharp_cal(z, sys, ab, zc):
    """Sharp rectangle with the Bonferroni half-width replaced by ``zc``.

    ``zc == 0.0`` returns ``plugin_interval(z, sys, ab)``. Otherwise
    ``R.report_box(expit(z - zc sigma), expit(z + zc sigma), x, xp, ab,
    targets=ids, method='sharp')``; ``report_box`` itself returns the fallback
    [0, 1] on InfeasibleRegion / NumericalFailure. As in ``report_response``, a
    rectangle that saturates in float64 (an endpoint <= 0 or >= 1) is also the
    fallback. With ``zc = norm.isf(ALPHA / (2 n))`` the result equals
    ``arm_sharp``.

    Two properties to keep in mind when choosing ``zc``:

    * Failure semantics differ on the two sides of zero. For ``zc > 0`` an
      InfeasibleRegion / NumericalFailure is the fallback [0, 1] (the library's
      rule for the sharp rectangle). For ``zc == 0`` the same exception
      propagates from ``plugin_interval`` and the arm is FAILED (see there).
    * The interval is not continuous at ``zc -> 0+``: ``report_box`` widens
      every endpoint by its output guard of about 1e-10, ``plugin_interval``
      adds none. So ``arm_sharp_cal(zc)`` for a tiny positive ``zc`` contains
      the ``zc = 0`` interval with a margin of about 1e-10 on each side.
      Coverage is scored with a tolerance of 1e-8 (``run_region.metric``), so
      this cannot change a coverage flag by more than a 1e-10 shift of an
      endpoint would.

    A negative or NaN ``zc`` raises ``InvalidInput`` (from the library)."""
    if zc == 0.0:
        return plugin_interval(z, sys, ab)
    ids = sys["ids"]
    half = zc * sys["sigma"]
    lower, upper = expit(z - half), expit(z + half)
    if np.any(lower <= 0) or np.any(upper >= 1):
        return R.fallback(ids, "confidence endpoint saturation")
    return R.report_box(lower, upper, sys["x"], sys["xp"], ab,
                        targets=ids, method="sharp")


# =============================================================================
# (6) Outer bounds for the 0.95 ball
# =============================================================================
def ring_schedule(n, K):
    """The K rings of ``ball_outer`` as a list of ``(k, b_k, rho_k)``,
    k = 1..K, with theta_k = (pi / 2) k / K, pin ``b_k = R_n cos(theta_{k-1})``
    (b_1 = R_n exactly) and competitor radius ``rho_k = R_n sin(theta_k)``
    (rho_K = R_n exactly). K = 1 gives the single product set (R_n, R_n)."""
    Rn = R_ball(n)
    rings = []
    for k in range(1, K + 1):
        b = Rn if k == 1 else Rn * math.cos((math.pi / 2) * (k - 1) / K)
        rho = Rn if k == K else Rn * math.sin((math.pi / 2) * k / K)
        rings.append((k, b, rho))
    return rings


def ball_outer(z, sys, ab, K):
    """Outer bound for the projection of the 0.95 ball.

    K == 1: one call
    ``G.response_bounds_region(z, sigma, x, xp, ab, zT=R_n, zO=R_n, R=R_n, ids)``.
    K > 1 (a ring refinement; ``ball_inner`` expects K = 16): for each target i
    separately
    and each ring of ``ring_schedule(n, K)`` the call
    ``G.response_bounds_region(z, sigma, x, xp, ab, b_k, rho_k, rho_k, [i])``;
    the interval is ``[min_k lower_k, max_k upper_k]``. If ANY call raises
    InfeasibleRegion or NumericalFailure, the whole report is
    ``R.fallback(ids, reason)``; a ring is never skipped.

    Returns ``(report, diag)``. ``diag`` has K, radius (R_n), calls, status
    ('interval' or 'fallback'), reason (fallback only) and, when status is
    'interval', ``targets``: one dict per target with target_index, ring_lower
    and ring_upper (the K ring endpoints) and, under 'lower' and 'upper', the
    call attaining the bound (first one on ties): ``{'k', 'b', 'rho', 'r'}`` with
    r the library's r_lower / r_upper of that call. These feed
    ``witness_start`` through ``ball_inner``.
    """
    ids = sys["ids"]
    n = sys["n"]
    sigma, x, xp = sys["sigma"], sys["x"], sys["xp"]
    Rn = R_ball(n)
    rings = ring_schedule(n, K)
    diag = dict(K=K, radius=Rn, calls=0, status="interval", targets=[])
    try:
        if K == 1:
            diag["calls"] = 1
            out = G.response_bounds_region(z, sigma, x, xp, ab, Rn, Rn, Rn, ids)
            per_target = [[row] for row in out["targets"]]
        else:
            per_target = []
            for i in ids:
                rows = []
                for _, b, rho in rings:
                    diag["calls"] += 1
                    out = G.response_bounds_region(z, sigma, x, xp, ab, b, rho, rho, [i])
                    rows.append(out["targets"][0])
                per_target.append(rows)
    except (I.InfeasibleRegion, I.NumericalFailure) as exc:
        diag.update(status="fallback", reason=str(exc), targets=None)
        return R.fallback(ids, exc), diag

    lowers, uppers = [], []
    for i, rows in zip(ids, per_target):
        ring_lower = [row["lower"] for row in rows]
        ring_upper = [row["upper"] for row in rows]
        k_lo = ring_lower.index(min(ring_lower))
        k_up = ring_upper.index(max(ring_upper))
        lowers.append(ring_lower[k_lo])
        uppers.append(ring_upper[k_up])
        diag["targets"].append(dict(
            target_index=int(i), ring_lower=ring_lower, ring_upper=ring_upper,
            lower=dict(k=rings[k_lo][0], b=rings[k_lo][1], rho=rings[k_lo][2],
                       r=rows[k_lo]["r_lower"]),
            upper=dict(k=rings[k_up][0], b=rings[k_up][1], rho=rings[k_up][2],
                       r=rows[k_up]["r_upper"])))
    return make_report(ids, lowers, uppers), diag


# =============================================================================
# (7) Optimizer copy and inner value of the 0.95 ball
# =============================================================================
def slsqp_extremum(z, sigma, x, xp, ab, target, sign, t0, cutoff,
                   maxiter=300, ftol=1e-10, start_a_ratio=None):
    """One SLSQP run of exactly the problem ``experiments.constrained_extrema``
    solves, from an arbitrary start ``t0``.

    Variables ``t = [e (n), log(a / S), log r]`` with ``q = expit(z + sigma e)``,
    ``a = S exp(t[n])``, ``r = exp(t[n + 1])``, ``S = x.sum()``.
    Minimizes ``sign * T_r(q_target)`` (sign = +1: lower endpoint, -1: upper)
    subject to the conservation equality
    ``[a (r - 1) + xp . T_r(q) - x . q] / S = 0``, the inequality
    ``cutoff - e . e >= 0`` and the bounds ``|e_j| <= sqrt(cutoff)``,
    ``log(ab[0] / S) <= t[n] <= log(ab[1] / S)``, ``-40 <= t[n + 1] <= 40``,
    with the analytic Jacobians of the original. ``sigma`` must be a scalar.

    Returns the per-fit record of the original: side ('lower' / 'upper'),
    start_a_ratio, success (``fit.success and |equality| < 1e-8 and
    cutoff - e.e >= -1e-7``), solver_success, status, message, iterations,
    evaluations, equality_residual, likelihood_slack, response
    (= sign * fit.fun), logr, parameters (= fit.x as a list).

    ``start_a_ratio`` is only stored: pass the a/S value the start was built
    from and it is recorded unchanged, as the original records it. If it is
    None, ``exp(t0[n])`` is recorded, which can differ from that value in the
    last digits. With ``t0 = standard_t0(z, sys, ab, ar)`` and
    ``start_a_ratio=ar`` the record equals, field for field, the corresponding
    entry of ``constrained_extrema(..., cutoff=cutoff)['fits']`` (the tests
    check this).
    """
    n = len(x)
    S = x.sum()
    bounds = [(-math.sqrt(cutoff), math.sqrt(cutoff))] * n
    bounds += [(math.log(ab[0] / S), math.log(ab[1] / S)), (-40, 40)]

    def unpack(t):
        return expit(z + sigma * t[:n]), S * math.exp(t[n]), math.exp(t[n + 1])

    def equality(t):
        q, a, r = unpack(t)
        return (a * (r - 1) + np.dot(xp, I.transport(q, r)) - np.dot(x, q)) / S

    def eqjac(t):
        q, a, r = unpack(t)
        d = 1 + (r - 1) * q
        u = q * (1 - q) / d ** 2
        v = r / d ** 2
        return np.r_[(xp * v - x) * q * (1 - q) * sigma / S, a * (r - 1) / S,
                     (a + xp @ u) * r / S]

    def obj(t):
        q, a, r = unpack(t)
        return sign * float(I.transport(q[target], r))

    def jac(t):
        q, a, r = unpack(t)
        d = 1 + (r - 1) * q[target]
        j = np.zeros(n + 2)
        j[target] = sign * r / d ** 2 * q[target] * (1 - q[target]) * sigma
        j[-1] = sign * q[target] * (1 - q[target]) / d ** 2 * r
        return j

    constraints = [
        {"type": "eq", "fun": equality, "jac": eqjac},
        {"type": "ineq", "fun": lambda t: cutoff - t[:n] @ t[:n],
         "jac": lambda t: np.r_[-2 * t[:n], 0, 0]},
    ]
    fit = minimize(obj, t0, jac=jac, bounds=bounds, constraints=constraints,
                   method="SLSQP", options={"maxiter": maxiter, "ftol": ftol})
    eq = abs(equality(fit.x))
    ineq = float(cutoff - fit.x[:n] @ fit.x[:n])
    good = bool(fit.success and eq < 1e-8 and ineq >= -1e-7)
    if start_a_ratio is None:
        start_a_ratio = float(math.exp(t0[n]))
    return {"side": "lower" if sign == 1 else "upper",
            "start_a_ratio": start_a_ratio,
            "success": good, "solver_success": bool(fit.success),
            "status": int(fit.status), "message": str(fit.message),
            "iterations": int(fit.nit), "evaluations": int(fit.nfev),
            "equality_residual": eq, "likelihood_slack": ineq,
            "response": float(sign * fit.fun), "logr": float(fit.x[-1]),
            "parameters": fit.x.tolist()}


def standard_t0(z, sys, ab, ar):
    """The start ``constrained_extrema`` builds for the scale ratio ``ar``
    (a/S units): ``[zeros(n), log(ar), log(r)]`` with
    ``r = I.solve_shift(expit(z), x, xp, ar * S)['r']``. ``ab`` is not used (the
    original does not use it for the start either); it is kept in the signature
    so that all start builders are called alike."""
    r = I.solve_shift(expit(z), sys["x"], sys["xp"], ar * sys["S"])["r"]
    return np.r_[np.zeros(sys["n"]), math.log(ar), math.log(r)]


def start_t0(z, sys, e0, a_ratio):
    """Start vector for an arbitrary start; log r is the solve_shift root at
    the start's (e, a): ``[e0, log(a_ratio), log(r)]`` with
    ``r = I.solve_shift(expit(z + sigma e0), x, xp, a_ratio * S)['r']``.
    ``a_ratio`` is in a/S units."""
    e0 = np.asarray(e0, float)
    q = expit(z + sys["sigma"] * e0)
    r = I.solve_shift(q, sys["x"], sys["xp"], a_ratio * sys["S"])["r"]
    return np.r_[e0, math.log(a_ratio), math.log(r)]


def witness_start(z, sys, ab, target, side, b, rho, r_star):
    """Witness start (the third start group of ``ball_inner``) for one outer
    call with pin ``b``, competitor radius ``rho`` and reported root ``r_star``
    (``r_lower`` for side 0, ``r_upper`` for side 1).

    On the grid ``g = linspace(-rho, rho, 2001)`` and for every j != target,
    ``h_j(g) = g_j(expit(z_j + sigma g); r*) - g_j(expit(z_j); r*)`` with
    ``g_j(q; r) = xp_j T_r(q) - x_j q`` and ``T_r(q) = r q / (1 - q + r q)``;
    ``s_j = +h_j`` for the lower endpoint and ``-h_j`` for the upper.
    ``e_j(mu) = argmax_g [s_j(g) - mu g^2]`` (first grid point on ties) at the
    smallest mu >= 0 found with ``sum_j e_j(mu)^2 <= rho^2``: mu = 0 if that
    holds, otherwise the upper end after doubling an upper end from 1.0 until
    it holds and 60 bisections. ``e_target = -b`` (side 0) or ``+b`` (side 1).
    If ``||e|| > R_n``: when ``|e_target| >= R_n`` the whole vector is scaled to
    norm R_n, otherwise ``e_{-target}`` is scaled to norm
    ``sqrt(R_n^2 - e_target^2)``.

    Returns ``(e, a_rule, a_other)``: the start error vector and the two scale
    values in ABSOLUTE units. ``a_rule`` is the envelope rule (side 0: ab[1] if
    r* >= 1 else ab[0]; side 1: the reverse), ``a_other`` the other endpoint.
    Raises if the construction fails (non-finite values, no feasible mu).
    """
    n = sys["n"]
    sigma, x, xp = sys["sigma"], sys["x"], sys["xp"]
    Rn = R_ball(n)
    others = [j for j in range(n) if j != target]
    grid = np.linspace(-rho, rho, WITNESS_GRID)
    grid_sq = grid ** 2

    def g_fun(q, xj, xpj):
        return xpj * (r_star * q / (1 - q + r_star * q)) - xj * q

    z_o = np.asarray(z)[others]
    x_o = x[others]
    xp_o = xp[others]
    q_grid = expit(z_o[:, None] + sigma * grid[None, :])          # (n - 1, 2001)
    h = g_fun(q_grid, x_o[:, None], xp_o[:, None]) - g_fun(expit(z_o), x_o, xp_o)[:, None]
    s = h if side == 0 else -h
    if not np.all(np.isfinite(s)):
        raise ValueError("witness_start: non-finite envelope on the grid")

    def pick(mu):
        return grid[np.argmax(s - mu * grid_sq[None, :], axis=1)]

    def fits_budget(e_o):
        return float(e_o @ e_o) <= rho * rho

    e_o = pick(0.0)
    if not fits_budget(e_o):
        lo, hi = 0.0, 1.0
        doublings = 0
        while not fits_budget(pick(hi)):
            lo, hi = hi, 2.0 * hi
            doublings += 1
            if doublings > 200:
                raise ValueError("witness_start: no multiplier satisfies the budget")
        for _ in range(WITNESS_BISECTIONS):
            mid = 0.5 * (lo + hi)
            if fits_budget(pick(mid)):
                hi = mid
            else:
                lo = mid
        e_o = pick(hi)

    e = np.zeros(n)
    e[others] = e_o
    e[target] = -b if side == 0 else b
    e = _shrink_into_ball(e, target, Rn)
    if not np.all(np.isfinite(e)):
        raise ValueError("witness_start: non-finite start")

    high_scale_binds = (r_star >= 1) if side == 0 else (r_star < 1)
    a_rule = float(ab[1]) if high_scale_binds else float(ab[0])
    a_other = float(ab[0]) if high_scale_binds else float(ab[1])
    return e, a_rule, a_other


def _shrink_into_ball(e, target, radius):
    """The shrink rule of the witness start. If ``||e|| <= radius`` the vector
    is returned unchanged. Otherwise, if
    ``|e_target| >= radius`` the whole vector is scaled to norm ``radius``; if
    ``|e_target| < radius`` only the other coordinates are scaled, to norm
    ``sqrt(radius^2 - e_target^2)``, and ``e_target`` is kept. Returns a new
    array."""
    e = np.array(e, dtype=float)
    norm_e = math.sqrt(float(e @ e))
    if norm_e <= radius:
        return e
    if abs(e[target]) >= radius:
        return e * (radius / norm_e)
    others = np.ones(len(e), dtype=bool)
    others[target] = False
    room = math.sqrt(radius * radius - e[target] * e[target])
    norm_others = math.sqrt(float(e[others] @ e[others]))
    e[others] = e[others] * (room / norm_others)
    return e


def random_starts(cell, fi, rep, target, side, n, scale, key=KEY_INNER,
                  count=N_RANDOM_STARTS):
    """Random starts inside the 0.95 ball (default stream: key 73).

    Draws from ``g = rng(key, cell, fi, rep, target, side)`` in exactly this
    order, for s = 0, 1, ..., count - 1: ``d = g.standard_normal(n)``,
    ``u = g.random()``, ``v = g.random()``; ``e_s = R_n u^(1/n) d / ||d||``;
    ``a/S = exp(log lo + v log(hi / lo))`` for s <= 11, ``lo`` for s = 12..15,
    ``hi`` for s = 16..19. Returns a list of ``count`` pairs ``(e, a_ratio)``.

    ``count > 20`` continues the same stream (s = 20, 21, ...) for the
    replacement starts of ``ball_inner``, with the log-uniform scale rule of
    s <= 11. The first 20 starts do not depend on ``count``.
    """
    g = rng(key, cell, fi, rep, target, side)
    Rn = R_ball(n)
    lo, hi = scale[0], scale[1]
    starts = []
    for s in range(count):
        d = g.standard_normal(n)
        u = g.random()
        v = g.random()
        e = Rn * u ** (1.0 / n) * d / math.sqrt(float(d @ d))
        if s <= 11 or s >= N_RANDOM_STARTS:
            a_ratio = math.exp(math.log(lo) + v * math.log(hi / lo))
        elif s <= 15:
            a_ratio = lo
        else:
            a_ratio = hi
        starts.append((e, a_ratio))
    return starts


def feasible_value(z, sys, ab, target, e, a, radius=None):
    """Feasibility repair and exact re-evaluation of a candidate: if
    ``e . e > radius^2`` then e is multiplied by
    ``(radius / ||e||) (1 - 1e-12)``; ``a`` (absolute units) is clipped to
    ``[ab[0], ab[1]]``; the value is
    ``I.solve_shift(expit(z + sigma e), x, xp, a)['response'][target]``.

    ``radius=None`` means the 0.95 ball: radius R_ball(n), with the test
    ``e . e > ball_cutoff(n)``. Returns ``(value, e_feasible, a_feasible)``;
    raises whatever ``solve_shift`` raises (e.g. on non-finite input).
    """
    e = np.array(e, dtype=float)
    if radius is None:
        radius = R_ball(sys["n"])
        cut = ball_cutoff(sys["n"])
    else:
        cut = radius * radius
    ee = float(e @ e)
    if ee > cut:
        e = e * ((radius / math.sqrt(ee)) * (1.0 - FEASIBLE_SHRINK))
    a = float(min(max(a, ab[0]), ab[1]))
    q = expit(z + sys["sigma"] * e)
    value = float(I.solve_shift(q, sys["x"], sys["xp"], a)["response"][target])
    return value, e, a


def _witness_source(diag, position, side):
    """(b, rho, r) of the outer call attaining the bound of one endpoint, read
    from a ``ball_outer`` diag; None if that report fell back or is missing."""
    if diag is None or diag.get("status") != "interval":
        return None
    row = diag["targets"][position]["lower" if side == 0 else "upper"]
    return row["b"], row["rho"], row["r"]


def _other_starts(z, sys, ab, scale, target, side, sources, randoms):
    """Own-axis, witness and random starts of one endpoint, in that order.

    Returns ``(starts, replaced, errors)``: ``starts`` is a list of
    ``(group, label, t0, a_ratio)`` (2 own-axis, 4 witness, 20 random; a
    witness start that cannot be built is replaced by the next spare random
    start s = 20, 21, ... and labelled as such; ``a_ratio`` is the start's a/S
    value), ``replaced`` their number and ``errors`` the reasons. ANY
    exception while a witness start is built leads to the replacement; its
    text is kept in ``errors``."""
    n = sys["n"]
    S = sys["S"]
    Rn = R_ball(n)
    starts = []
    errors = []
    replaced = 0
    spare = N_RANDOM_STARTS

    axis = np.zeros(n)
    axis[target] = (-AXIS_FRACTION if side == 0 else AXIS_FRACTION) * Rn
    for name, ratio in (("lo", scale[0]), ("hi", scale[1])):
        starts.append(("axis", "axis:" + name, start_t0(z, sys, axis, ratio), ratio))

    for group, source in sources:
        built = None
        if source is None:
            errors.append(f"{group}: outer report unavailable")
        else:
            try:
                built = witness_start(z, sys, ab, target, side, *source)
            except Exception as exc:
                errors.append(f"{group}: {exc!r}")
        for which in ("rule", "other"):
            t0 = None
            if built is not None:
                a_abs = built[1] if which == "rule" else built[2]
                ratio = a_abs / S
                try:
                    t0 = start_t0(z, sys, built[0], ratio)
                except Exception as exc:
                    errors.append(f"{group}:{which}: {exc!r}")
            if t0 is None:
                e_r, ratio_r = randoms[spare]
                label = f"random:{spare}:replaces:{group}:{which}"
                starts.append(("random", label, start_t0(z, sys, e_r, ratio_r), ratio_r))
                spare += 1
                replaced += 1
            else:
                starts.append((group, f"{group}:{which}", t0, ratio))

    for s in range(N_RANDOM_STARTS):
        e_r, ratio_r = randoms[s]
        starts.append(("random", f"random:{s}", start_t0(z, sys, e_r, ratio_r), ratio_r))
    return starts, replaced, errors


def _run_start(book, problem, group, label, t0, a_ratio):
    """Run SLSQP from ``t0`` unless a start with the same ``t0`` (to the last
    bit) was already run for this endpoint. Returns the index of its fit in
    ``book['fits']``; duplicates are recorded in ``book['duplicates']``.
    ``a_ratio`` (the start's a/S value) is stored in the fit record."""
    token = t0.tobytes()
    if token in book["seen"]:
        book["duplicates"].append(label)
        return book["seen"][token]
    z, sys, ab, target, sign, cutoff = problem
    fit = slsqp_extremum(z, sys["sigma"], sys["x"], sys["xp"], ab, target, sign, t0,
                         cutoff, maxiter=C["maxiter"], ftol=C["ftol"],
                         start_a_ratio=a_ratio)
    index = len(book["fits"])
    book["seen"][token] = index
    book["fits"].append(fit)
    book["origin"].append((group, label))
    return index


def ball_inner(z, sys, ab, scale, cell, fi, rep, diag16, diag1, key=KEY_INNER):
    """Multistart inner value of the 0.95 ball, and the three-start local
    value.

    For each target and side, multistart SLSQP over (e, a) with
    ``||e||_2 <= R_n`` (cutoff ``ball_cutoff(n)``) and a in the scale interval,
    from 29 starts in this order:
      3 standard   e = 0, a/S in ``starts_for(scale)``            ('standard')
      2 own-axis   e = -/+ 0.999 R_n u_target, a/S in {lo, hi}     ('axis')
      4 witness    ``witness_start`` from the K = 16 ring attaining the bound
                   (a_rule, a_other), then from K = 1               ('witness16',
                   'witness1'); ``diag16`` / ``diag1`` are the diags of
                   ``ball_outer(z, sys, ab, 16)`` / ``(…, 1)``
      20 random    ``random_starts(cell, fi, rep, target, side, n, scale, key)``
    A witness start that cannot be built (outer report fell back, or the
    construction raises) is replaced by the next random start of the same
    stream (s = 20, 21, ...) and counted. Starts with identical ``t0`` (to the
    last bit) are run once. Every returned ``fit.x``, accepted or not, goes
    through ``feasible_value``; e = 0 at ab[0] and ab[1] are always candidates.
    The inner endpoint is the minimum (side 0) / maximum (side 1) of the
    re-evaluated values (first candidate on ties): a true inner bound.

    A candidate is dropped only if its re-evaluation raises one of the
    library's own exceptions (InvalidInput, e.g. non-finite fit parameters;
    InfeasibleRegion; NumericalFailure) or OverflowError. The drop is counted
    (``n_dropped``) and its label and error text are stored
    (``drop_errors``). Any other exception propagates, so that the caller
    marks the arm FAILED; it is not turned into a drop. A user of the result
    should report ``dropped_candidates`` and ``witness_failures``; both are
    expected to be 0.

    Returns ``(report_inner, report_local3, diag)``.
    ``report_local3`` is what ``arm_profile(z, sys, ab, scale, ball_cutoff(n))``
    returns: the accepted optimizer values of the 3 standard starts with the
    profile method's own rule (fallback if an endpoint is missing or
    lower > upper + 1e-8).
    ``diag`` keys: cutoff, radius, key; ``endpoints`` (targets outer, sides
    inner), each with target_index, side, n_starts (29), n_distinct, duplicates
    (labels run once), n_failed_fits (fits not accepted by the profile rule),
    n_dropped, drop_errors, witness_replaced, witness_errors, best (value, e, a in absolute
    units, group, label of the candidate that gives the endpoint) and
    group_best (best re-evaluated value per start group, 'zero' = the e = 0
    candidates; a start that duplicates an earlier one counts for the earlier
    group); totals n_distinct_min, failed_fits, dropped_candidates,
    witness_failures; ``local3`` = {failed_starts, starts, cutoff} as
    ``arm_profile``'s diag; ``time`` = wall / cpu seconds of the three standard
    starts (standard_wall_s, standard_cpu_s) and of everything else
    (rest_wall_s, rest_cpu_s).
    """
    n = sys["n"]
    ids = sys["ids"]
    S = sys["S"]
    Rn = R_ball(n)
    cutoff = ball_cutoff(n)
    ratios = starts_for(scale)
    standard_labels = ("standard:lo", "standard:mid", "standard:hi")

    clock = dict(standard_wall_s=0.0, standard_cpu_s=0.0, rest_wall_s=0.0, rest_cpu_s=0.0)
    endpoints = []
    inner = {0: [], 1: []}             # side -> endpoint per target
    local3 = {0: [], 1: []}            # side -> optimizer endpoint or None
    local3_failed = 0
    local3_starts = 0

    for position, target in enumerate(ids):
        for side in (0, 1):
            sign = 1 if side == 0 else -1
            problem = (z, sys, ab, target, sign, cutoff)
            book = dict(fits=[], origin=[], seen={}, duplicates=[])

            # --- the three standard starts (the local value), timed on their own
            wall, cpu = time.perf_counter(), time.process_time()
            standard_index = []
            for label, ratio in zip(standard_labels, ratios):
                t0 = standard_t0(z, sys, ab, ratio)
                standard_index.append(
                    _run_start(book, problem, "standard", label, t0, ratio))
            accepted = [book["fits"][k]["response"] for k in standard_index
                        if book["fits"][k]["success"]]
            if accepted:
                local3[side].append(min(accepted) if side == 0 else max(accepted))
            else:
                local3[side].append(None)
            local3_failed += sum(not book["fits"][k]["success"] for k in standard_index)
            local3_starts += len(standard_index)
            clock["standard_wall_s"] += time.perf_counter() - wall
            clock["standard_cpu_s"] += time.process_time() - cpu

            # --- all other starts, re-evaluation of every candidate
            wall, cpu = time.perf_counter(), time.process_time()
            randoms = random_starts(cell, fi, rep, target, side, n, scale, key,
                                    count=N_RANDOM_STARTS + 4)
            sources = [("witness16", _witness_source(diag16, position, side)),
                       ("witness1", _witness_source(diag1, position, side))]
            others, replaced, errors = _other_starts(z, sys, ab, scale, target, side,
                                                     sources, randoms)
            for group, label, t0, ratio in others:
                _run_start(book, problem, group, label, t0, ratio)

            candidates = []
            drop_errors = []
            for (group, label), fit in zip(book["origin"], book["fits"]):
                try:
                    params = fit["parameters"]
                    a_fit = S * math.exp(params[n])
                    value, e_f, a_f = feasible_value(z, sys, ab, target, params[:n], a_fit)
                except (I.InvalidInput, I.InfeasibleRegion, I.NumericalFailure,
                        OverflowError) as exc:
                    drop_errors.append(f"{label}: {exc!r}")
                    continue
                candidates.append(dict(group=group, label=label, value=value, e=e_f, a=a_f))
            for label, a_zero in (("zero:lo", ab[0]), ("zero:hi", ab[1])):
                value, e_f, a_f = feasible_value(z, sys, ab, target, np.zeros(n), a_zero)
                candidates.append(dict(group="zero", label=label, value=value, e=e_f, a=a_f))

            best = candidates[0]
            group_best = {}
            for cand in candidates:
                better = cand["value"] < best["value"] if side == 0 else \
                    cand["value"] > best["value"]
                if better:
                    best = cand
                seen_value = group_best.get(cand["group"])
                if seen_value is None:
                    group_best[cand["group"]] = cand["value"]
                elif side == 0:
                    group_best[cand["group"]] = min(seen_value, cand["value"])
                else:
                    group_best[cand["group"]] = max(seen_value, cand["value"])
            inner[side].append(best["value"])
            clock["rest_wall_s"] += time.perf_counter() - wall
            clock["rest_cpu_s"] += time.process_time() - cpu

            endpoints.append(dict(
                target_index=int(target), side=side,
                n_starts=len(standard_index) + len(others),
                n_distinct=len(book["fits"]), duplicates=list(book["duplicates"]),
                n_failed_fits=sum(not fit["success"] for fit in book["fits"]),
                n_dropped=len(drop_errors), drop_errors=drop_errors,
                witness_replaced=replaced, witness_errors=errors,
                best=dict(value=best["value"], e=best["e"].tolist(), a=best["a"],
                          group=best["group"], label=best["label"]),
                group_best=group_best))

    report_inner = make_report(ids, inner[0], inner[1])
    report_local3 = _profile_glue(ids, local3[0], local3[1])
    diag = dict(
        cutoff=cutoff, radius=Rn, key=key, endpoints=endpoints,
        n_distinct_min=min(ep["n_distinct"] for ep in endpoints),
        failed_fits=sum(ep["n_failed_fits"] for ep in endpoints),
        dropped_candidates=sum(ep["n_dropped"] for ep in endpoints),
        witness_failures=sum(ep["witness_replaced"] for ep in endpoints),
        local3=dict(failed_starts=local3_failed, starts=local3_starts, cutoff=cutoff),
        time=clock)
    return report_inner, report_local3, diag


# =============================================================================
# (8) Vectorized response for searches over many points
# =============================================================================
def _row_dot(M, w):
    """``sum_j M[k, j] * w[j]`` for every row k of ``M`` (shape (N, n)), added
    column by column in the order j = 0, 1, ..., n - 1 with elementwise numpy
    operations. Unlike the BLAS product ``M @ w``, whose rounding depends on the
    shape of the batch and on the position of a row in it, the value of row k
    depends only on ``M[k]`` and ``w``."""
    total = M[:, 0] * w[0]
    for j in range(1, M.shape[1]):
        total = total + M[:, j] * w[j]
    return total


def responses_batch(E, a, z, sigma, x, xp, return_info=False):
    """Responses of many models at once.

    ``E`` has shape (N, n): error vectors in the code sign convention, so row k
    has ``q = expit(z + sigma E[k])``. ``a`` is a scalar or an array of shape
    (N,) of scales in absolute units. For every row the positive root r of
    ``H(r) = a (r - 1) + sum_j xp_j T_r(q_j) - sum_j x_j q_j`` is found by a
    safeguarded Newton iteration in ``s = log r``: a sign bracket is kept (built
    by doubling from [-1, 1]), a Newton step leaving the bracket is replaced by
    a bisection step, and a row stops when its scaled residual
    ``|H| / max(sum x, sum xp, a)`` is below 1e-13, when its bracket has shrunk
    to rounding, or after 200 iterations.

    Batch independence. Every operation is elementwise or a fixed-order sum
    over the n coordinates (``_row_dot``), so the result of a row is the same,
    bit for bit, whatever other rows are in the batch and wherever the row
    stands in it. A search over many points may therefore be chunked freely.
    The tests check this with single-row, sliced and permuted batches.

    Errors. ``I.InvalidInput`` if E, z, sigma, x or xp is not finite or has the
    wrong shape, if x or xp has a negative entry, or if any ``a`` is not finite
    and positive (the conditions of ``solve_shift``; unlike ``solve_shift`` the
    work is done on the logit scale, so a q that rounds to 0 or 1 in float64 is
    not an error). ``I.NumericalFailure`` if a row has no sign bracket or ends
    with a scaled residual that is not below 1e-13; this is raised whether or
    not ``return_info`` is set, so a result that is returned is converged.

    Returns ``(r, resp)`` with ``r`` of shape (N,) and ``resp`` of shape (N, n),
    ``resp[k, j] = T_r(q_j) = expit(logit q_j + log r)``. With
    ``return_info=True`` a third value is returned for diagnostics:
    ``{'iterations', 'max_scaled_residual', 'not_converged'}`` (the last is
    always 0 on return). Agrees with ``I.solve_shift`` to about 1e-12 in the
    response.
    """
    E = np.atleast_2d(np.asarray(E, float))
    x = np.asarray(x, float)
    xp = np.asarray(xp, float)
    z = np.asarray(z, float)
    sigma = np.asarray(sigma, float)
    if E.ndim != 2 or E.shape[1] == 0:
        raise I.InvalidInput("responses_batch: E must have shape (N, n) with n >= 1")
    N, n = E.shape
    if x.shape != (n,) or xp.shape != (n,) or z.shape != (n,) or sigma.shape not in ((), (n,)):
        raise I.InvalidInput("responses_batch: z, x, xp must have shape (n,) and "
                             "sigma must be a scalar or have shape (n,)")
    if not (np.all(np.isfinite(E)) and np.all(np.isfinite(z)) and np.all(np.isfinite(sigma))):
        raise I.InvalidInput("responses_batch: E, z and sigma must be finite")
    if not (np.all(np.isfinite(x)) and np.all(np.isfinite(xp))
            and np.all(x >= 0) and np.all(xp >= 0)):
        raise I.InvalidInput("responses_batch: x and xp must be finite and non-negative")
    a_input = np.asarray(a, float)
    if a_input.shape not in ((), (N,)):
        raise I.InvalidInput("responses_batch: a must be a scalar or have shape (N,)")
    if not (np.all(np.isfinite(a_input)) and np.all(a_input > 0)):
        raise I.InvalidInput("responses_batch: every a must be finite and positive")
    a = np.broadcast_to(a_input, (N,)).astype(float)

    logit_q = z[None, :] + sigma * E
    xq = _row_dot(expit(logit_q), x)
    mass = np.maximum(max(float(x.sum()), float(xp.sum())), a)

    def residual(rows, s):
        """H and dH/ds on the given rows at s (both of shape (len(rows),))."""
        T = expit(logit_q[rows] + s[:, None])
        H = a[rows] * np.expm1(s) + _row_dot(T, xp) - xq[rows]
        dH = a[rows] * np.exp(s) + _row_dot(T * (1.0 - T), xp)
        return H, dH

    # Sign bracket H(lo) < 0 <= H(hi) in s = log r, by doubling outward.
    every = np.arange(N)
    lo = np.full(N, -1.0)
    hi = np.full(N, 1.0)
    for _ in range(9):                    # at most [-512, 512]
        rows = every[residual(every, lo)[0] >= 0]
        if rows.size == 0:
            break
        lo[rows] *= 2.0
    for _ in range(9):
        rows = every[residual(every, hi)[0] < 0]
        if rows.size == 0:
            break
        hi[rows] *= 2.0
    if np.any(residual(every, lo)[0] >= 0) or np.any(residual(every, hi)[0] < 0):
        raise I.NumericalFailure("responses_batch: no sign bracket for a row")

    s = np.zeros(N)
    final = np.full(N, np.inf)            # scaled residual at the returned s
    active = every.copy()
    iterations = 0
    while active.size > 0:
        s_act = s[active]
        H, dH = residual(active, s_act)
        scaled = np.abs(H) / mass[active]
        final[active] = scaled
        if iterations == 200:
            break
        below = H < 0
        lo[active[below]] = s_act[below]
        hi[active[~below]] = s_act[~below]
        tight = (hi[active] - lo[active]) <= 4.0 * np.spacing(np.abs(s_act) + 1.0)
        keep = ~((scaled < 1e-13) | tight)
        active = active[keep]
        step = s_act[keep] - H[keep] / dH[keep]
        inside = np.isfinite(step) & (step > lo[active]) & (step < hi[active])
        s[active] = np.where(inside, step, 0.5 * (lo[active] + hi[active]))
        iterations += 1

    not_converged = every[~(final < 1e-13)]
    if not_converged.size > 0:
        raise I.NumericalFailure(
            f"responses_batch: {not_converged.size} of {N} rows not converged "
            f"(largest scaled residual {float(np.max(final[not_converged])):.3e}; "
            f"first rows {not_converged[:5].tolist()})")
    r = np.exp(s)
    resp = expit(logit_q + s[:, None])
    if return_info:
        info = dict(iterations=iterations,
                    max_scaled_residual=float(final.max()) if N > 0 else 0.0,
                    not_converged=0)
        return r, resp, info
    return r, resp


# =============================================================================
# (9) JSON files
# =============================================================================
NAN_MARK = "NaN_numerical_failure"       # what I.json_safe writes for NaN
INF_MARK = "infinity"                    # ... for +inf
NEG_INF_MARK = "-infinity"               # ... for -inf
assert I.json_safe([float("nan"), float("inf"), float("-inf")]) == \
    [NAN_MARK, INF_MARK, NEG_INF_MARK]


def nan_paths(obj, limit=10):
    """Where ``obj`` (nested dicts, lists, tuples, numpy arrays and scalars)
    holds a NaN: a list of at most ``limit`` paths such as
    ``'arms.sharp.lower[1]'``. An empty list means there is none. Infinite
    values are not reported (they have a JSON encoding, see ``decode_json``)."""
    found = []

    def walk(value, path):
        if len(found) >= limit:
            return
        if isinstance(value, dict):
            for key, item in value.items():
                walk(item, f"{path}.{key}" if path else str(key))
        elif isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")
        elif isinstance(value, np.ndarray):
            if value.dtype.kind == "f":
                for index in np.argwhere(np.isnan(value)):
                    found.append(f"{path}{index.tolist()}")
            elif value.dtype.kind == "O":
                walk(value.tolist(), path)
        elif isinstance(value, (float, np.floating)):
            if math.isnan(value):
                found.append(path or "<top level>")

    walk(obj, "")
    return found[:limit]


def decode_json(obj):
    """Undo ``I.json_safe``'s encoding of infinities in parsed JSON: every
    string that is exactly ``'infinity'`` becomes ``float('inf')`` and
    ``'-infinity'`` becomes ``float('-inf')``, at any depth of dicts and lists.
    The NaN marker ``'NaN_numerical_failure'`` raises ValueError: no file
    written by this module contains it. Returns a new object."""
    if isinstance(obj, dict):
        return {key: decode_json(value) for key, value in obj.items()}
    if isinstance(obj, list):
        return [decode_json(value) for value in obj]
    if isinstance(obj, str):
        if obj == INF_MARK:
            return math.inf
        if obj == NEG_INF_MARK:
            return -math.inf
        if obj == NAN_MARK:
            raise ValueError("decode_json: the file holds a NaN marker")
    return obj


def write_json(path, obj):
    """Write ``obj`` as JSON: ``I.json_safe``, indent=1, allow_nan=False, key
    order as given. Raises ValueError if ``obj`` holds a NaN (``json_safe``
    would otherwise store it as a string and ``allow_nan=False`` could never
    object). +/-inf are written as 'infinity' / '-infinity'; read the file back
    with ``read_json``. The parent directory is created; the file is replaced
    atomically."""
    bad = nan_paths(obj)
    if bad:
        raise ValueError(f"write_json({path}): NaN at {bad}")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(I.json_safe(obj), indent=1, allow_nan=False) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def read_json(path):
    """Read a JSON file written by ``write_json`` and decode its infinities
    with ``decode_json``."""
    return decode_json(json.loads(Path(path).read_text()))


# =============================================================================
# (10) Run infrastructure
# =============================================================================
LIBRARY_FILES = ("src/riscpool/region.py", "src/riscpool/identification.py",
                 "src/riscpool/identification_reporting.py",
                 "bounds/experiments.py", "bounds/region/run_region.py",
                 "bounds/region/configs/panel.json")

# Manifest fields that must be unchanged for an interrupted run to resume.
RESUME_FIELDS = ("run", "python", "numpy", "scipy", "cpu_model",
                 "panel_seed", "thread_env", "sha256", "items", "items_sha256",
                 "extra")

RUNTIME_WRITE_SECONDS = 10.0     # the runtime file is refreshed at least this often


def sha256_file(path):
    """Hex sha256 of a file's bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _utc_now():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _cpu_model():
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or platform.machine()


def _repo_file(entry, what):
    """Resolve ``entry`` (absolute, or relative to this directory) to an
    existing file inside the repository. Returns ``(absolute path,
    repository-relative posix string)``; raises with a clear message
    otherwise."""
    path = Path(entry)
    if not path.is_absolute():
        path = HERE / path
    path = path.resolve()
    try:
        relative = path.relative_to(REPO)
    except ValueError:
        raise ValueError(f"{what} {str(entry)!r} resolves to {path}, which is "
                         f"outside the repository {REPO}") from None
    if not path.is_file():
        raise FileNotFoundError(f"{what} {str(entry)!r}: {path} does not exist "
                                f"(relative paths are taken from {HERE})")
    return path, relative.as_posix()


def manifest(run, extra=None):
    """Manifest of a run: what was computed, with which code and on which
    software. Returns a dict with

      run, created_utc, python, numpy, scipy, cpu_model, cpu_count,
      thread_env (the four thread variables), threadpools (the pool list of
      ``one_thread_check`` without the library file paths, None without
      threadpoolctl), loadavg (os.getloadavg()), panel_seed, sha256, extra

    ``sha256`` maps repository-relative paths to hex digests, in this order:
    every ``*.py`` under this directory, subdirectories included (sorted by
    relative path); region.py, identification.py, identification_reporting.py,
    experiments.py, run_region.py, panel.json. If ``extra`` has the key
    ``'input_files'`` (a list of paths, absolute or relative to this
    directory, e.g. 'results/conservative_constants.json'), each is hashed
    into the same block, so it takes part in the resume check of
    ``run_records``; a path outside the repository or a missing file raises.
    ``extra`` itself is stored under 'extra' (input_files as
    repository-relative paths).
    """
    extra = dict(extra or {})
    pools = one_thread_check()
    if pools is not None:
        pools = [{key: value for key, value in pool.items() if key != "filepath"}
                 for pool in pools]
    digests = {}
    scripts = sorted(HERE.rglob("*.py"), key=lambda p: p.relative_to(HERE).as_posix())
    for path in scripts:
        digests[path.relative_to(REPO).as_posix()] = sha256_file(path)
    for rel in LIBRARY_FILES:
        digests[rel] = sha256_file(REPO / rel)
    if "input_files" in extra:
        inputs = []
        for entry in extra["input_files"]:
            path, relative = _repo_file(entry, "input file")
            digests[relative] = sha256_file(path)
            inputs.append(relative)
        extra["input_files"] = inputs
    return dict(run=run, created_utc=_utc_now(), python=sys.version,
                numpy=np.__version__, scipy=scipy.__version__,
                cpu_model=_cpu_model(), cpu_count=os.cpu_count(),
                thread_env={name: os.environ.get(name) for name in _THREAD_VARS},
                threadpools=pools,
                loadavg=list(os.getloadavg()), panel_seed=C["seed"],
                sha256=digests, extra=extra)


_SORT_TOKEN = re.compile(r"([A-Za-z_]+)([0-9]+)")


def default_sort_key(record):
    """Sort key of a record: its id split on ':'. A token of decimal digits is
    compared as an integer (so '4:0:10' sorts after '4:0:9'); a token of
    letters followed by digits, such as 'E10', as (letters, integer) (so 'E10'
    sorts after 'E2'); any other token as a string. Tokens of the first kind
    sort before the second, the second before the third."""
    key = []
    for token in str(record["id"]).split(":"):
        match = _SORT_TOKEN.fullmatch(token)
        if re.fullmatch(r"[0-9]+", token):
            key.append((0, "", int(token)))
        elif match:
            key.append((1, match.group(1), int(match.group(2))))
        else:
            key.append((2, token, 0))
    return tuple(key)


def _sorted_records(records, sort_key):
    """``records`` sorted by ``(sort_key(record), id)``. Raises if two records
    share a sort key: the order would then rest on the tie-break alone, which
    the caller did not ask for (ids such as '5:1' and '05:1')."""
    key = sort_key or default_sort_key
    ordered = sorted(records, key=lambda rec: (key(rec), rec["id"]))
    for first, second in zip(ordered, ordered[1:]):
        if key(first) == key(second):
            raise RuntimeError(f"records {first['id']!r} and {second['id']!r} have the "
                               "same sort key; the sort key must separate all ids")
    return ordered


def _read_gz(path):
    """Parsed lines of a ``.jsonl.gz`` file, not decoded."""
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_records(run):
    """Read ``RESULTS/<run>.jsonl.gz`` and return its records (list of dicts,
    in the sorted order they were written), with 'infinity' / '-infinity'
    decoded to floats (``decode_json``). This is also what ``run_records``
    returns."""
    return decode_json(_read_gz(RESULTS / f"{run}.jsonl.gz"))


def _run_paths(run):
    """The files of a run under RESULTS."""
    return dict(final=RESULTS / f"{run}.jsonl.gz",
                part=RESULTS / f"{run}.jsonl.part",
                runtime=RESULTS / f"runtime_{run}.json",
                manifest=RESULTS / f"manifest_{run}.json",
                lock=RESULTS / f"{run}.lock")


def _lock_run(run):
    """Take the exclusive lock of a run (``flock`` on ``RESULTS/<run>.lock``)
    without waiting. Returns the open file descriptor; closing it releases the
    lock. Raises RuntimeError if another process holds it. The empty lock file
    is left in place."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(_run_paths(run)["lock"], os.O_RDWR | os.O_CREAT, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        os.close(descriptor)
        raise RuntimeError(f"run {run}: another process is working on this run "
                           f"(lock {_run_paths(run)['lock']} is held)") from None
    return descriptor


def _items_digest(items):
    """sha256 of the JSON text of ``[[id, args], ...]`` in the given order: the
    identity of what a run computes, used by the resume check."""
    try:
        text = json.dumps(I.json_safe([[record_id, args] for record_id, args in items]),
                          allow_nan=False)
    except TypeError as exc:
        raise ValueError("run_records: item arguments must be JSON-serializable "
                         f"(numbers, strings, lists, tuples, dicts, numpy values): {exc}")
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _manifest_differences(saved, current):
    """Fields of RESUME_FIELDS in which the saved manifest of an interrupted
    run differs from the manifest of the present invocation, as a list of
    readable strings (empty if the run may resume)."""
    now = json.loads(json.dumps(I.json_safe(current), allow_nan=False))
    differences = []
    for field in RESUME_FIELDS:
        old_value, new_value = saved.get(field), now.get(field)
        if old_value == new_value:
            continue
        if field == "sha256" and isinstance(old_value, dict):
            names = sorted(name for name in set(old_value) | set(new_value)
                           if old_value.get(name) != new_value.get(name))
            differences.append(f"sha256 of {names}")
        else:
            differences.append(f"{field} (saved {str(old_value)[:120]!r}, "
                               f"now {str(new_value)[:120]!r})")
    return differences


_WORK = None      # the work function of the running run_records call (fork-inherited)


def _guarded(item):
    """Top-level wrapper executed for one item: call the work function and turn
    any exception into a FAILED record. A record with a top-level 'status' key
    or with a NaN anywhere is also FAILED. Returns ``(record, wall seconds, cpu
    seconds)`` of this call; the times are summed by the parent and are not
    part of the record."""
    record_id, args = item
    wall = time.perf_counter()
    cpu = time.process_time()
    try:
        record = _WORK(args)
        if not isinstance(record, dict) or record.get("id") != record_id:
            raise ValueError(f"work() must return a dict with id {record_id!r}")
        if "status" in record:
            raise ValueError("work() returned a top-level 'status' key; that key is "
                             "reserved for run_records (OK / FAILED)")
        bad = nan_paths(record)
        if bad:
            raise ValueError(f"work() returned NaN at {bad}")
        out = {"id": record_id, "status": "OK"}
        for name, value in record.items():
            if name != "id":
                out[name] = value
        out = I.json_safe(out)
        json.dumps(out, allow_nan=False)        # fail here, not in the writer
    except Exception as exc:
        out = {"id": record_id, "status": "FAILED", "error": repr(exc),
               "traceback": traceback.format_exc()}
    return out, time.perf_counter() - wall, time.process_time() - cpu


def _worker_init(parent_pid, inherited_descriptors):
    """Initializer of every worker process. Closes the file descriptors it
    inherited from the parent (the run lock and the ``.part`` file belong to
    the parent alone) and asks the kernel to kill this worker when the parent
    dies (Linux ``prctl(PR_SET_PDEATHSIG, SIGKILL)``), so that a killed run
    leaves no orphan behind."""
    for descriptor in inherited_descriptors:
        os.close(descriptor)
    pr_set_pdeathsig = 1
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.prctl(pr_set_pdeathsig, int(signal.SIGKILL), 0, 0, 0) != 0:
        raise OSError(ctypes.get_errno(), "prctl(PR_SET_PDEATHSIG) failed")
    if os.getppid() != parent_pid:           # the parent died before the call
        os._exit(1)


def _run_in_workers(run, todo, workers, inherited_descriptors, store):
    """Run ``_guarded`` over ``todo`` in ``workers`` forked processes and pass
    each result to ``store`` in the parent. At most ``4 * workers`` items are
    submitted ahead. If a worker process dies (killed, out of memory, crash in
    native code) the pool reports it and this raises RuntimeError at once; the
    records stored so far stay in the ``.part`` file and the run can resume."""
    context = multiprocessing.get_context("fork")
    executor = concurrent.futures.ProcessPoolExecutor(
        max_workers=workers, mp_context=context, initializer=_worker_init,
        initargs=(os.getpid(), tuple(inherited_descriptors)))
    window = 4 * workers
    pending = {}                         # future -> position of its item in todo
    position = 0
    try:
        while position < len(todo) or pending:
            while position < len(todo) and len(pending) < window:
                pending[executor.submit(_guarded, todo[position])] = position
                position += 1
            finished, _ = concurrent.futures.wait(
                pending, return_when=concurrent.futures.FIRST_COMPLETED)
            for future in sorted(finished, key=pending.get):
                del pending[future]
                store(future.result())
    except concurrent.futures.process.BrokenProcessPool as exc:
        executor.shutdown(wait=False, cancel_futures=True)
        raise RuntimeError(f"run {run}: a worker process died ({exc}); the finished "
                           "records are kept, start the run again to resume") from exc
    except BaseException:
        executor.shutdown(wait=False, cancel_futures=True)
        raise
    executor.shutdown(wait=True)


def _read_part(part):
    """Records already in a ``.part`` file. A trailing partial line (no newline
    at its end, or a last line that is not valid JSON) is cut off with
    ``os.truncate``, so the finished lines before it are never rewritten; a
    damaged line anywhere else raises."""
    if not part.exists():
        return []
    data = part.read_bytes()
    records = []
    good_until = 0                        # byte offset just after the last good line
    offset = 0
    while offset < len(data):
        newline = data.find(b"\n", offset)
        if newline < 0:
            break                         # text after the last newline: partial
        line = data[offset:newline]
        try:
            records.append(json.loads(line.decode("utf-8")))
        except ValueError:
            if newline != len(data) - 1:
                number = data.count(b"\n", 0, offset) + 1
                raise RuntimeError(f"{part}: line {number} is not valid JSON") from None
            break                         # a damaged last line counts as partial
        offset = newline + 1
        good_until = offset
    if good_until != len(data):
        os.truncate(part, good_until)
    return records


def _log(run, message):
    """Print a line and append it (with a UTC stamp) to LOGS/<run>.log."""
    line = f"{_utc_now()} {run} {message}"
    print(line, flush=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    with (LOGS / f"{run}.log").open("a") as handle:
        handle.write(line + "\n")


def run_records(run, items, work, workers, extra_manifest=None, log_every=250,
                sort_key=None, overwrite=False, warmup=None):
    """Run ``work`` over ``items`` and store one JSON record per item; an
    interrupted run can be resumed.

    ``items``: ordered list of ``(id_string, args_tuple)`` with distinct ids;
    the arguments must be JSON-serializable (they enter the manifest as a
    digest). ``work(args_tuple)``: returns a JSON-serializable dict whose
    ``'id'`` equals the item's id. It runs in ``workers`` forked single-threaded
    processes or, for ``workers == 1``, in a plain loop in this process.
    ``warmup``: optional callable run once in the parent before any item (use
    ``warm_caches``); workers are forked afterwards and inherit its caches, so
    no record's timers contain cache construction.

    Records. Any exception in ``work`` gives the record ``{'id', 'status':
    'FAILED', 'error', 'traceback'}``; so does a returned dict with a top-level
    'status' key (reserved) or with a NaN anywhere. Other records get
    ``'status': 'OK'``. Records must not depend on the worker count; then the
    final file does not either. +/-inf are stored as 'infinity' / '-infinity'
    and decoded again by ``load_records`` (see the module docstring).

    Writing. The parent is the only writer: each finished record is appended
    as ``json.dumps(I.json_safe(rec), allow_nan=False)`` plus a newline to
    ``RESULTS/<run>.jsonl.part`` and flushed. On completion the records are
    sorted by ``(sort_key(record), id)`` (default ``default_sort_key``; two ids
    with the same sort key raise, for the default key before any work is
    done), written to ``RESULTS/<run>.jsonl.gz`` (gzip with mtime 0 and no file
    name, so equal records give equal bytes) and the ``.part`` file is removed.

    One run at a time. The call holds an exclusive lock on
    ``RESULTS/<run>.lock``; a second process working on the same run raises.

    Resume. On restart a trailing partial line of the ``.part`` file is cut
    off and finished ids (OK or FAILED) are skipped. The manifest
    ``RESULTS/manifest_<run>.json`` is written when the run first starts; a
    later start raises, naming the fields, unless every field of
    ``RESUME_FIELDS`` is unchanged: run, python, numpy, scipy, cpu_model,
    panel_seed, thread_env, the sha256 block (all scripts of this directory,
    library files, input files), the number of items, the digest of the item
    list (ids and arguments, in order) and ``extra``. Worker count, load and
    time may differ; they are appended per invocation to the manifest's
    ``invocations`` list (the top-level ``workers`` is the first invocation's).

    Finished runs. A finished run (manifest marked complete) is never
    overwritten: starting it again raises, with or without its result file.
    ``supersede(run)`` moves a run's files away together.
    ``overwrite=True`` (meant for pilot runs and tests) first deletes the
    run's result, manifest, runtime and part files. If a crash hit between writing
    the result file and marking the manifest complete, the next start only
    finishes that bookkeeping.

    Dead workers. If a worker process dies, the call raises RuntimeError
    instead of waiting for a result that will never come; start again to
    resume. Workers are killed by the kernel when the parent dies.

    Log and runtime. A log line (stdout and ``LOGS/<run>.log``) with the count,
    elapsed wall seconds and load averages is written every ``log_every``
    records. ``RESULTS/runtime_<run>.json`` is kept up to date (at every log
    line, at least every 10 s while records arrive, and in a ``finally`` block
    when the call ends with a result or an exception; a process killed
    outright loses at most what happened since the last refresh) and holds one
    entry per invocation:
    start / end UTC, finished, workers, wall_s, resumed_records, new_records,
    worker_wall_s and worker_cpu_s (time measured around each ``work`` call in
    the process that ran it, summed), load averages at start and end, logged
    samples, python / numpy / scipy. On completion it also gets start_utc,
    end_utc, wall_s and worker_cpu_s / worker_wall_s summed over invocations,
    workers (last invocation) and workers_by_invocation, records, ok, failed,
    the load averages and ``cpu_s_sum``: the sum of the records' own top-level
    'cpu_s' fields (None if no record has one), with ``cpu_s_missing`` the
    number of OK records without one (a warning is logged if it is not 0).

    ``extra_manifest`` is passed to ``manifest(run, extra)``. Returns the
    sorted list of records, decoded as by ``load_records``.
    """
    items = list(items)
    ids = [record_id for record_id, _ in items]
    if not all(isinstance(record_id, str) for record_id in ids):
        raise ValueError("run_records: item ids must be strings")
    if len(set(ids)) != len(ids):
        raise ValueError("run_records: item ids are not distinct")
    if sort_key is None:
        _sorted_records([{"id": record_id} for record_id in ids], None)
    lock = _lock_run(run)
    try:
        return _run_records_locked(run, items, ids, work, workers, extra_manifest,
                                   log_every, sort_key, overwrite, warmup, lock)
    finally:
        os.close(lock)


def _run_records_locked(run, items, ids, work, workers, extra_manifest, log_every,
                        sort_key, overwrite, warmup, lock):
    """The body of ``run_records``, executed while the run's lock is held."""
    global _WORK
    paths = _run_paths(run)
    part, final = paths["part"], paths["final"]
    manifest_path, runtime_path = paths["manifest"], paths["runtime"]
    if overwrite:
        for path in (part, final, manifest_path, runtime_path):
            if path.exists():
                path.unlink()

    # --- manifest: new run, or a resume that must match the saved manifest
    current = manifest(run, extra_manifest)
    current.update(workers=workers, items=len(items),
                   items_sha256=_items_digest(items), complete=False, invocations=[])
    if manifest_path.exists():
        run_manifest = json.loads(manifest_path.read_text())
        if run_manifest.get("complete"):
            if final.exists():
                raise RuntimeError(
                    f"{final} exists: a finished run is never overwritten (call "
                    "supersede(run) first)")
            raise RuntimeError(
                f"run {run}: its manifest is marked complete but {final.name} is "
                "missing; call supersede(run) to move the remaining files away")
        differences = _manifest_differences(run_manifest, current)
        if differences:
            raise RuntimeError(f"run {run}: refusing to resume, the manifest differs "
                               "in: " + "; ".join(differences))
    else:
        leftovers = [path.name for path in (part, final, runtime_path) if path.exists()]
        if leftovers:
            raise RuntimeError(f"run {run}: {leftovers} exist without a manifest; "
                               "call supersede(run) to move them away")
        run_manifest = current

    # --- what is already done
    if final.exists():                    # crash after the result file was written
        stored = _read_gz(final)
        if part.exists():
            part.unlink()
    else:
        stored = _read_part(part)
    stored_ids = [rec["id"] for rec in stored]
    if len(set(stored_ids)) != len(stored_ids) or not set(stored_ids) <= set(ids):
        raise RuntimeError(f"run {run}: the stored records have duplicate or unknown ids")
    if final.exists() and sorted(stored_ids) != sorted(ids):
        raise RuntimeError(f"run {run}: {final.name} does not hold exactly the items")
    finished_ids = set(stored_ids)
    todo = [item for item in items if item[0] not in finished_ids]

    # --- bookkeeping of this invocation
    runtime = (json.loads(runtime_path.read_text()) if runtime_path.exists()
               else dict(run=run, invocations=[]))
    runtime["complete"] = False
    clock = time.perf_counter()
    invocation = dict(start_utc=_utc_now(), end_utc=None, finished=False,
                      workers=workers, wall_s=0.0, resumed_records=len(stored),
                      new_records=0, worker_wall_s=0.0, worker_cpu_s=0.0,
                      loadavg_start=list(os.getloadavg()), loadavg_end=None,
                      load_samples=[], python=sys.version, numpy=np.__version__,
                      scipy=scipy.__version__)
    runtime["invocations"].append(invocation)
    run_manifest.setdefault("invocations", []).append(
        dict(start_utc=invocation["start_utc"], workers=workers,
             loadavg=invocation["loadavg_start"], python=sys.version,
             numpy=np.__version__, scipy=scipy.__version__))
    write_json(manifest_path, run_manifest)      # the manifest exists before any record
    write_json(runtime_path, runtime)
    _log(run, f"start: {len(items)} items, {len(stored)} already done, "
              f"{workers} worker(s), load {invocation['loadavg_start']}")
    last_write = time.perf_counter()     # when the runtime file was last written

    try:
        if warmup is not None:
            warmup()
        _WORK = work
        if todo:
            with part.open("a") as handle:
                def store(result):
                    """Append one finished record and update the books."""
                    nonlocal last_write
                    record, wall, cpu = result
                    handle.write(json.dumps(I.json_safe(record), allow_nan=False) + "\n")
                    handle.flush()
                    now = time.perf_counter()
                    invocation["new_records"] += 1
                    invocation["worker_wall_s"] += wall
                    invocation["worker_cpu_s"] += cpu
                    invocation["wall_s"] = now - clock
                    count = len(stored) + invocation["new_records"]
                    at_log_line = invocation["new_records"] % log_every == 0
                    if at_log_line:
                        load = list(os.getloadavg())
                        invocation["load_samples"].append(
                            dict(records=count, wall_s=now - clock, loadavg=load))
                        _log(run, f"{count}/{len(items)} records, {now - clock:.1f} s, "
                                  f"load {load}")
                    if at_log_line or now - last_write >= RUNTIME_WRITE_SECONDS:
                        write_json(runtime_path, runtime)
                        last_write = now

                if workers == 1:
                    for item in todo:
                        store(_guarded(item))
                else:
                    _run_in_workers(run, todo, workers, (lock, handle.fileno()), store)
    finally:
        _WORK = None
        invocation["wall_s"] = time.perf_counter() - clock
        invocation["end_utc"] = _utc_now()
        invocation["loadavg_end"] = list(os.getloadavg())
        write_json(runtime_path, runtime)

    # --- completion: sorted, deterministic gzip file
    if not final.exists():
        records = _read_part(part)
        if sorted(rec["id"] for rec in records) != sorted(ids):
            raise RuntimeError(f"run {run}: record ids do not match the items")
        records = _sorted_records(records, sort_key)
        tmp = final.with_name(final.name + ".tmp")
        with tmp.open("wb") as raw:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw, mtime=0) as zipped:
                for rec in records:
                    line = json.dumps(I.json_safe(rec), allow_nan=False) + "\n"
                    zipped.write(line.encode("utf-8"))
        os.replace(tmp, final)
        if part.exists():
            part.unlink()
    records = _read_gz(final)

    # --- completion: runtime file, then the manifest (its 'complete' flag is last)
    invocation["finished"] = True
    invocation["wall_s"] = time.perf_counter() - clock
    invocation["end_utc"] = _utc_now()
    def has_cpu(rec):
        value = rec.get("cpu_s")
        return isinstance(value, (int, float)) and not isinstance(value, bool)

    cpu_values = [rec["cpu_s"] for rec in records if has_cpu(rec)]
    n_failed = sum(rec["status"] != "OK" for rec in records)
    cpu_missing = sum(rec["status"] == "OK" and not has_cpu(rec) for rec in records)
    if cpu_missing:
        _log(run, f"WARNING: {cpu_missing} OK record(s) have no numeric top-level "
                  "'cpu_s'; cpu_s_sum does not cover them (worker_cpu_s does)")
    invocations = runtime["invocations"]
    runtime.update(
        complete=True,
        start_utc=invocations[0]["start_utc"],
        end_utc=invocation["end_utc"],
        wall_s=sum(inv["wall_s"] for inv in invocations),
        worker_wall_s=sum(inv.get("worker_wall_s", 0.0) for inv in invocations),
        worker_cpu_s=sum(inv.get("worker_cpu_s", 0.0) for inv in invocations),
        cpu_s_sum=sum(cpu_values) if cpu_values else None,
        cpu_s_missing=cpu_missing,
        workers=workers,
        workers_by_invocation=[inv["workers"] for inv in invocations],
        records=len(records), ok=len(records) - n_failed, failed=n_failed,
        loadavg_start=invocations[0]["loadavg_start"],
        loadavg_end=invocation["loadavg_end"],
        load_samples=[s for inv in invocations for s in inv["load_samples"]])
    write_json(runtime_path, runtime)
    run_manifest["complete"] = True
    run_manifest["records"] = len(records)
    write_json(manifest_path, run_manifest)
    _log(run, f"done: {len(records)} records ({n_failed} FAILED), "
              f"{invocation['wall_s']:.1f} s this invocation")
    return decode_json(records)


def supersede(run, stamp=None):
    """Move a run's files away together: the result file, the ``.part`` file,
    the runtime file and the manifest, whichever exist, go
    unchanged to ``RESULTS/superseded/<stamp>/`` (``stamp`` defaults to the UTC
    time, e.g. 20261119T101500Z). The log file stays where it is and gets a
    line. Afterwards ``run_records(run, ...)`` starts the run afresh. Raises
    if the run has no files, if a file of that name is already in the target
    directory, or if another process holds the run's lock. Returns the target
    directory."""
    lock = _lock_run(run)
    try:
        paths = _run_paths(run)
        present = [paths[name] for name in ("final", "part", "runtime", "manifest")
                   if paths[name].exists()]
        if not present:
            raise FileNotFoundError(f"run {run}: nothing to supersede in {RESULTS}")
        if stamp is None:
            stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        target = RESULTS / "superseded" / stamp
        clashes = [path.name for path in present if (target / path.name).exists()]
        if clashes:
            raise FileExistsError(f"{target} already holds {clashes}")
        target.mkdir(parents=True, exist_ok=True)
        for path in present:              # the manifest moves last
            os.replace(path, target / path.name)
        _log(run, f"superseded: moved {[path.name for path in present]} to "
                  f"{Path(RESULTS.name) / target.relative_to(RESULTS)}")
        return target
    finally:
        os.close(lock)


def one_thread_check():
    """Assert that every BLAS / OpenMP thread pool of this process has one
    thread. Uses threadpoolctl when importable and
    returns its pool list; otherwise only checks the environment variables and
    returns None. It runs when this module is imported and whenever a manifest
    is built (so at every start of ``run_records``)."""
    for name in _THREAD_VARS:
        if os.environ.get(name) != "1":
            raise RuntimeError(f"{name} is not 1")
    try:
        import threadpoolctl
    except ImportError:
        return None
    pools = threadpoolctl.threadpool_info()
    wrong = [pool for pool in pools if pool.get("num_threads") != 1]
    if wrong:
        raise RuntimeError(f"thread pools with more than one thread: {wrong}")
    return pools


# The import itself verifies the thread pools: the environment check at the top
# of this file cannot see a numpy that was loaded before the variables were set.
one_thread_check()
