"""Shared helpers of the analyses in this directory.

Imported by every script here. The methods themselves come from ``evalcore``,
which wraps the library and the panel code. This module adds

  * the output locations,
  * the aggregation of records into per-cell and pooled panel statistics,
  * the stratified bootstrap of paired width differences,
  * the digest used to compare two computations of the same records.
"""
import sys
sys.dont_write_bytecode = True          # evalcore refuses to be imported otherwise
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import evalcore as core                # must come before numpy (thread limits)

import hashlib
import json

import numpy as np

HERE = core.HERE
REPO = core.REPO
RESULTS = core.RESULTS

# Random streams used only by the analyses in this directory. core.rng(*keys)
# is run_region.rng, that is default_rng(SeedSequence([2027092102, *keys])).
#   rng(STREAM_KEY, SUB_FRESH, n, block)    fresh source-coverage draws
#   rng(STREAM_KEY, SUB_BOOT, cell)         bootstrap resamples
#   key STREAM_KEY * 1000 + SUB_START       random local starts
STREAM_KEY, SUB_FRESH, SUB_BOOT, SUB_START = 1939, 1, 2, 3

# Conservative calibration: level, failure probability and the fresh draws on
# which the source coverage is estimated.
CAL_P = 0.9501
CAL_ETA = 1e-4
FRESH_BLOCKS = 40
FRESH_BLOCK_SIZE = 100_000

CELLS = tuple(range(6))
FIXTURES = tuple(range(5))
REPS = tuple(range(200))
N_OF_CELL = {0: 3, 1: 3, 2: 3, 3: 12, 4: 12, 5: 30}

# Keys whose value depends on the machine and the load. They are left out of
# the determinism digest. Any key ending in _wall_s or _cpu_s is a timing too,
# so a per-stage timer is excluded without being listed here.
TIMING_KEYS = frozenset(("elapsed_s", "cpu_s", "wall_s", "worker_wall_s",
                         "worker_cpu_s", "seconds", "budget_s_used",
                         "grid_wall_s"))
TIMING_SUFFIXES = ("_wall_s", "_cpu_s")


def is_timing(key):
    """True for a record field that holds a measured duration."""
    return key in TIMING_KEYS or str(key).endswith(TIMING_SUFFIXES)


# ---------------------------------------------------------------------------
# output locations
# ---------------------------------------------------------------------------
def out_json(name):
    """Path of a summary output, ``results/<name>.json``."""
    return RESULTS / f"{name}.json"


def write_out(name, obj):
    """Write the summary output ``results/<name>.json`` and return its path."""
    path = out_json(name)
    RESULTS.mkdir(parents=True, exist_ok=True)
    core.write_json(path, obj)
    return path


def run_extra(analysis, **kw):
    """``extra_manifest`` for ``core.run_records``: the name of the analysis
    and the settings of the run. They are stored in the run's manifest, and an
    interrupted run resumes only if they are unchanged. A caller may pass
    ``input_files``, a list of files the run reads (for example the output of
    a calibration step); their sha256 enters the manifest as well."""
    return dict(analysis=analysis, **kw)


# ---------------------------------------------------------------------------
# determinism
# ---------------------------------------------------------------------------
def strip_timing(obj):
    """``obj`` with every timing key removed, recursively. Timings differ
    between runs on a loaded machine and are compared separately."""
    if isinstance(obj, dict):
        return {k: strip_timing(v) for k, v in obj.items() if not is_timing(k)}
    if isinstance(obj, list):
        return [strip_timing(v) for v in obj]
    return obj


def digest(obj):
    """sha256 of the canonical JSON of ``obj`` with timings stripped. Used to
    compare a recomputation with stored records; NaN is refused by
    ``allow_nan=False``, and +/-inf arrives already encoded as a string by
    ``core.write_json``."""
    text = json.dumps(strip_timing(json_safe(obj)), sort_keys=True,
                      separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def json_safe(obj):
    """``identification.json_safe`` as ``core.write_json`` applies it, so that
    a digest taken in memory equals a digest taken of the written file."""
    from riscpool import identification as I
    return I.json_safe(obj)


# ---------------------------------------------------------------------------
# panel aggregation
# ---------------------------------------------------------------------------
def wilson(k, n):
    """The Wilson interval of the panel code, ``experiments.wilson``."""
    return core.wilson(int(k), int(n))


def arm_rows(records, arm):
    """``(record, arm_dict)`` for every record that has ``arm``, in record order.
    A record whose status is not OK, or whose arm is missing, is reported by the
    caller rather than silently dropped: this helper also returns the lists of
    both kinds of id."""
    rows, bad_record, missing = [], [], []
    for rec in records:
        if rec.get("status") != "OK":
            bad_record.append(rec["id"])
            continue
        got = rec.get("arms", {}).get(arm)
        if got is None:
            missing.append(rec["id"])
            continue
        rows.append((rec, got))
    return rows, bad_record, missing


def summarize_arm(records, arm, cells=CELLS):
    """Panel statistics of one arm, per cell and pooled.

    Returns a dict with, for each cell key and for 'pooled':
      n_vectors, mean_width, mean_width_by_fixture (five means),
      mean_width_of_fixture_means, joint_covered, coverage, coverage_wilson,
      opportunities, determinate, determinate_pct, false, abstain,
      statuses (report status counts), mean_elapsed_s, mean_cpu_s.
    """
    rows, bad_record, missing = arm_rows(records, arm)
    by_cell = {c: [] for c in cells}
    for rec, got in rows:
        if rec["cell"] in by_cell:
            by_cell[rec["cell"]].append((rec, got))

    def block(pairs):
        if not pairs:
            return None
        widths = np.array([p[1]["width"] for p in pairs], float)
        covered = int(sum(bool(p[1]["joint_covered"]) for p in pairs))
        decisions = [lab for p in pairs for lab in p[1]["decisions"]]
        false_flags = [f for p in pairs for f in p[1]["false_flags"]]
        opportunities = len(decisions)
        determinate = sum(lab != "undetermined" for lab in decisions)
        by_fixture = {}
        for rec, got in pairs:
            by_fixture.setdefault(rec["fixture"], []).append(got["width"])
        fixture_means = [float(np.mean(by_fixture[fi])) for fi in sorted(by_fixture)]
        statuses = {}
        for _, got in pairs:
            statuses[got["status"]] = statuses.get(got["status"], 0) + 1
        return dict(
            n_vectors=len(pairs),
            mean_width=float(widths.mean()),
            mean_width_by_fixture=fixture_means,
            mean_width_of_fixture_means=float(np.mean(fixture_means)),
            joint_covered=covered,
            coverage=covered / len(pairs),
            coverage_wilson=wilson(covered, len(pairs)),
            opportunities=opportunities,
            determinate=int(determinate),
            determinate_pct=100.0 * determinate / opportunities if opportunities else None,
            false=int(sum(false_flags)),
            abstain=int(opportunities - determinate),
            statuses=statuses,
            mean_elapsed_s=float(np.mean([p[1]["elapsed_s"] for p in pairs])),
            mean_cpu_s=float(np.mean([p[1].get("cpu_s") or 0.0 for p in pairs])),
        )

    out = {"arm": arm, "by_cell": {str(c): block(by_cell[c]) for c in cells},
           "pooled": block([p for c in cells for p in by_cell[c]]),
           "records_not_ok": bad_record, "arm_missing": missing}
    return out


def gain(mean_a, mean_b):
    """Percent by which ``mean_b`` is lower than ``mean_a``, from unrounded means."""
    if mean_a is None or mean_b is None or mean_a == 0:
        return None
    return 100.0 * (mean_a - mean_b) / mean_a


def paired_widths(records, arm_a, arm_b, cells=CELLS):
    """Per-vector width of two arms on the vectors where both are present.

    Returns ``(ids, cell, fixture, width_a, width_b)`` as parallel lists, so a
    caller can resample whole vectors within fixtures.
    """
    index_b = {}
    for rec, got in arm_rows(records, arm_b)[0]:
        index_b[rec["id"]] = got["width"]
    ids, cell, fixture, wa, wb = [], [], [], [], []
    for rec, got in arm_rows(records, arm_a)[0]:
        if rec["id"] in index_b and rec["cell"] in cells:
            ids.append(rec["id"])
            cell.append(rec["cell"])
            fixture.append(rec["fixture"])
            wa.append(got["width"])
            wb.append(index_b[rec["id"]])
    return ids, np.array(cell), np.array(fixture), np.array(wa), np.array(wb)


def bootstrap_diff(cell, fixture, wa, wb, resamples=10_000):
    """Mean paired width difference ``wb - wa`` with a 95% interval from
    resampling whole vectors within fixtures.

    Each stratum is one ``(cell, fixture)`` pair and is resampled with
    replacement to its own size; the stream is ``rng(1939, 2, cell)`` of the
    smallest cell present, so the resample is a function of the strata only.
    Returns mean, [lo, hi], and the number of strata.
    """
    diff = np.asarray(wb, float) - np.asarray(wa, float)
    strata = sorted(set(zip(cell.tolist(), fixture.tolist())))
    index = {key: np.flatnonzero((cell == key[0]) & (fixture == key[1]))
             for key in strata}
    total = sum(len(v) for v in index.values())
    if total != len(diff):
        raise AssertionError("bootstrap_diff: strata do not partition the vectors")
    g = core.rng(STREAM_KEY, SUB_BOOT, int(min(cell)) if len(cell) else 0)
    draws = np.empty(resamples, float)
    for b in range(resamples):
        total_sum = 0.0
        for key in strata:
            idx = index[key]
            pick = g.integers(0, len(idx), size=len(idx))
            total_sum += diff[idx[pick]].sum()
        draws[b] = total_sum / len(diff)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return dict(mean=float(diff.mean()), ci95=[float(lo), float(hi)],
                strata=len(strata), resamples=resamples,
                kind="monte-carlo")


def decision_transfer(records, arm_from, arm_to, cells=CELLS):
    """Threshold opportunities that change between two arms.

    Returns counts of: opportunities compared, abstentions of ``arm_from`` that
    ``arm_to`` makes determinate and correct, the same but incorrect,
    determinations of ``arm_from`` that ``arm_to`` abstains on (lost), and
    determinations whose side is reversed.
    """
    index = {rec["id"]: got for rec, got in arm_rows(records, arm_to)[0]}
    gained = gained_wrong = lost = reversed_ = compared = 0
    for rec, got in arm_rows(records, arm_from)[0]:
        other = index.get(rec["id"])
        if other is None or rec["cell"] not in cells:
            continue
        for lab_a, lab_b, bad_b in zip(got["decisions"], other["decisions"],
                                       other["false_flags"]):
            compared += 1
            if lab_a == "undetermined" and lab_b != "undetermined":
                gained += 1
                gained_wrong += bool(bad_b)
            elif lab_a != "undetermined" and lab_b == "undetermined":
                lost += 1
            elif (lab_a != "undetermined" and lab_b != "undetermined"
                  and lab_a != lab_b):
                reversed_ += 1
    return dict(opportunities=compared, gained=gained, gained_incorrect=gained_wrong,
                lost=lost, reversed=reversed_)


# ---------------------------------------------------------------------------
# small formatting helpers for the markdown tables
# ---------------------------------------------------------------------------
def fmt(value, decimals):
    """``value`` with a fixed number of decimals, by plain ``format``, so the
    printed value is Python's own rounding of the float. None gives 'n/a'."""
    if value is None:
        return "n/a"
    return f"{value:.{decimals}f}"


def md_table(header, rows):
    """A GitHub-flavoured markdown table from a header list and row lists."""
    out = ["| " + " | ".join(str(h) for h in header) + " |",
           "|" + "|".join("---" for _ in header) + "|"]
    for row in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in row) + " |")
    return "\n".join(out)
