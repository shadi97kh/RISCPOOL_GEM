"""Recompute the records of a run and compare them with the stored ones.

Run from the repository root:

    python bounds/additional/verify_records.py rerun <run> [...] [--workers 10]
                                               [--subset id,id,...]
    python bounds/additional/verify_records.py recompare <run> [...]

``<run>`` is the name of a record file in ``results/`` without its extension:
baseline_panel, baseline_fixed_scale, conservative_region, gaussian_ball_n3,
independent_rectangle, gaussian_ball_large_n, gaussian_ball_fixed_scale or
relaxation_analysis.

``rerun`` recomputes the run in a fresh process under the name ``<run>_rerun``
and compares the two record sets after stripping timings, which are the only
fields allowed to differ. With ``--subset`` only the listed record ids are
recomputed and compared. It prints the digest of each side, the number of
differing records and the first differences, and stores the comparison in
``results/reruns.json``. The stored run is never overwritten: the rerun writes
its own files. The comparison is exact, so a difference in the last digit of
one number is reported as a difference. The exit status is 1 if any run
differs.

``recompare`` repeats the comparison for a run and a rerun already on disk.

The work function and the warmup of each run are imported from the script that
defines the run, so a rerun executes the same code path as the original run and
not a copy of it. A rerun whose warmup differs from the original's would not be
a determinism check at all; the registry below keeps the two together.
"""
import sys
sys.dont_write_bytecode = True
from pathlib import Path

if str(Path(__file__).resolve().parent) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import analysis_common as K
import evalcore as core

import argparse


def work_of(run):
    """The ``(items, work, extra, warmup)`` of a run, by run name.

    The warmup is part of the registration: ``conservative_calibration`` loads
    its boxes into a module global in the parent process, and a rerun that
    used a different warmup would recompute nothing but failures.
    """
    import baseline_panel as S
    import conservative_calibration as A
    import gaussian_ball as B
    import relaxation_analysis as C
    if run == S.PANEL:
        return (S.panel_items(), S.work_panel,
                K.run_extra("baseline", stage="panel"), core.warm_caches)
    if run == S.FIXED:
        return (S.fixed_items(), S.work_fixed,
                K.run_extra("baseline", stage="fixed_scale",
                            fixed_scale=S.FIXED_SCALE), core.warm_caches)
    if run == A.RUN:
        return (A.panel_items(), A.work_region,
                K.run_extra("conservative_calibration", stage="region"),
                A.load_boxes)
    if run in B.RUN_OF.values():
        return B.registered(run)
    if run == C.RUN:
        return (C.vector_items(), C.work_vector,
                K.run_extra("relaxation_analysis",
                            input_files=[str(K.out_json(A.CONSTANTS))]),
                core.warm_caches)
    raise KeyError(f"no work function registered for run {run!r}")


def compare(run, workers, subset=None, recompute=True):
    """Recompute ``run`` under ``<run>_rerun`` and compare with the stored run.

    ``subset`` restricts both the recomputation and the comparison to the
    given record ids. ``recompute=False`` compares two runs already on disk:
    the records do not need computing again to be compared again, and
    recomputing them would be refused, since a finished run is never
    overwritten.
    """
    items, work, extra, warmup = work_of(run)
    if subset is not None:
        keep = set(subset)
        items = [it for it in items if it[0] in keep]
    rerun = f"{run}_rerun"
    if recompute:
        core.run_records(rerun, items, work, workers,
                         extra_manifest=dict(extra, rerun_of=run), warmup=warmup)
    first = {r["id"]: r for r in core.load_records(run)}
    if subset is not None:
        first = {rid: rec for rid, rec in first.items() if rid in keep}
    second = {r["id"]: r for r in core.load_records(rerun)}
    common = sorted(set(first) & set(second))
    differences = []
    for rid in common:
        a, b = K.strip_timing(first[rid]), K.strip_timing(second[rid])
        if K.digest(a) != K.digest(b):
            differences.append(rid)
    out = dict(
        run=run, rerun=rerun, workers=workers,
        records_first=len(first), records_second=len(second),
        compared=len(common),
        only_in_first=sorted(set(first) - set(second)),
        only_in_second=sorted(set(second) - set(first)),
        digest_first=K.digest([K.strip_timing(first[r]) for r in common]),
        digest_second=K.digest([K.strip_timing(second[r]) for r in common]),
        differing_records=len(differences), first_differences=differences[:10],
        subset=None if subset is None else sorted(subset))
    out["identical"] = (out["digest_first"] == out["digest_second"]
                        and not out["only_in_first"] and not out["only_in_second"])
    return out


def store_rerun(result):
    """Add one comparison to ``results/reruns.json``, replacing an earlier
    comparison of the same run."""
    path = K.out_json("reruns")
    have = core.read_json(path) if path.is_file() else {"comparisons": []}
    have["comparisons"] = [c for c in have["comparisons"]
                           if c["run"] != result["run"]] + [result]
    have["comparisons"].sort(key=lambda c: c["run"])
    have["all_identical"] = all(c["identical"] for c in have["comparisons"])
    K.write_out("reruns", have)
    return path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=("rerun", "recompare"))
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--subset", default=None,
                    help="comma list of record ids, for an expensive run")
    args = ap.parse_args()
    subset = args.subset.split(",") if args.subset else None
    bad = 0
    for run in args.runs:
        result = compare(run, args.workers, subset,
                         recompute=args.command == "rerun")
        store_rerun(result)
        mark = "IDENTICAL" if result["identical"] else "DIFFERS"
        print(f"{mark}  {run}: compared {result['compared']} records, "
              f"{result['differing_records']} differ, digest "
              f"{result['digest_first'][:16]} vs {result['digest_second'][:16]}")
        if not result["identical"]:
            bad += 1
            print("  first differences:", result["first_differences"])
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
