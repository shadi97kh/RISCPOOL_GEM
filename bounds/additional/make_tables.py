"""Write the paper's text and tables for the analyses of this directory.

Run from the repository root:

    python bounds/additional/make_tables.py

Writes ``tables/additional_main.tex``, the computational-evaluation section of
the paper with its table of mean widths, and
``tables/additional_appendix.tex``, the appendix on the calibration comparison,
the Gaussian ball and the relaxation analysis.

The numbers of the conservative calibration, the Gaussian ball, the independent
rectangle and the relaxation analysis are formatted from
``results/conservative_calibration.json``, ``results/gaussian_ball.json`` and
``results/relaxation_analysis.json`` and from the records
``relaxation_analysis.jsonl.gz``, ``gaussian_ball_n3.jsonl.gz`` and
``baseline_panel.jsonl.gz``, so the generated files cannot disagree with those
results. The sentences that quote other results of the repository (sharp
bounds against conservative propagation, timing, profile likelihood, the
general-purpose optimizer) are fixed text.
"""
import gzip
import json

import numpy as np
from pathlib import Path

HERE = Path(__file__).resolve().parent
RES = HERE / "results"
OUT = HERE / "tables"


def load(name):
    return json.loads((RES / f"{name}.json").read_text())


A, B, C = (load("conservative_calibration"), load("gaussian_ball"),
           load("relaxation_analysis"))
cal = A["calibration"]
n3, rect, large, fixed = B["n3"], B["rectangle"], B["large_n"], B["fixed_scale"]
m, p, eta, k = cal["m"], cal["p"], cal["eta"], cal["k"][0]


def row(block, cell, arm):
    return next(r for r in block["rows"] if r["cell"] == cell and r["arm"] == arm)


def w(block, cell, arm):
    return block["summaries"][arm]["by_cell"][cell]["mean_width"]


def f4(x):
    return f"{x:.4f}"


def sci(x, d=2):
    """LaTeX scientific notation."""
    mant, exp = f"{x:.{d}e}".split("e")
    return rf"{mant}\times10^{{{int(exp)}}}"


def intc(x):
    return f"{x:,}".replace(",", "{,}")


# ------------------------------------------------- relaxation analysis
def dual_stats():
    """Endpoint differences between the bracketed Q_i extrema and the dual."""
    rows = []
    with gzip.open(RES / "relaxation_analysis.jsonl.gz", "rt") as fh:
        for line in fh:
            rec = json.loads(line)
            for target, entry in rec["per_target"].items():
                ii, iii = entry["levels"]["ii_Qi"], entry["levels"]["iii_dual"]
                rows.append((rec["cell"], "lower", ii["lower"] - iii["lower"]))
                rows.append((rec["cell"], "upper", iii["upper"] - ii["upper"]))
    large = [r for r in rows if abs(r[2]) > 1e-8]
    return dict(n=len(rows), max_abs=max(abs(r[2]) for r in rows), small=len(rows) - len(large),
                large=len(large), large_min=min(abs(r[2]) for r in large),
                cells=sorted({r[0] for r in large}), sides=sorted({r[1] for r in large}))


dual = dual_stats()


def joint_bootstrap(resamples=10_000):
    """Paired width difference, ball outer bracket minus sharp, pooled over cells
    0-2, with a percentile interval that respects the dependence in the panel:
    cells 0 and 1 share systems and standardized noise, so their observation
    vectors are resampled with the same replicate indices; cell 2 is resampled
    separately. Resampling is of whole vectors within systems, so the interval
    is conditional on the five systems of each cell."""
    def records(run):
        with gzip.open(RES / f"{run}.jsonl.gz", "rt") as fh:
            return {r["id"]: r for r in map(json.loads, fh)}
    ball, base = records("gaussian_ball_n3"), records("baseline_panel")
    width = lambda arm: float(np.mean(np.array(arm["upper"]) - np.array(arm["lower"])))
    D = np.empty((3, 5, 200))
    for c in range(3):
        for f in range(5):
            for rep_ in range(200):
                i = f"{c}:{f}:{rep_}"
                D[c, f, rep_] = width(ball[i]["arms"]["ball_outer_bb"]) - width(base[i]["arms"]["sharp"])
    rng = np.random.default_rng(np.random.SeedSequence([1939, 4]))
    rows = np.arange(5)[:, None]
    shared = D[0] + D[1]
    draws = np.empty(resamples)
    for b in range(resamples):
        i01 = rng.integers(0, 200, size=(5, 200))
        i2 = rng.integers(0, 200, size=(5, 200))
        draws[b] = (shared[rows, i01].sum() + D[2][rows, i2].sum()) / D.size
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return dict(mean=float(D.mean()), lo=float(lo), hi=float(hi), resamples=resamples)


jb = joint_bootstrap()
assert abs(jb["mean"] - n3["paired_vs_reference"]["ball_outer_bb"]["mean"]) < 1e-12
assert dual["cells"] == [1] and dual["sides"] == ["lower"], dual
cp, cq = C["by_rule"]["plugin"], C["by_rule"]["conservative"]
opt = C["optimization"]
wa = {r["cell"]: r for r in A["widths"]}
dec = {(r["cell"], r["arm"]): r for r in A["decisions"]}
sharp_determinate_pct = A["arms"]["sharp"]["pooled"]["determinate_pct"]
tr = A["transfer_region_plugin_to_conservative"]
gap = n3["gap"]
pooled_n3 = lambda arm: row(n3, "pooled", arm)
pooled_large = lambda arm: row(large, "pooled", arm)
pooled_fixed = lambda arm: row(fixed, "pooled", arm)
pooled_verdicts = large["verdicts"]["pooled"]
fc = cal["fresh_coverage"]
R = B["ball"]["radius"]
cells_meta = {"0": "3/.05", "1": "3/.2", "2": "3/.2", "3": "12/.05", "4": "12/.2", "5": "30/.2"}

# ------------------------------------------------------------- main text
prof = lambda c: A["arms"]["profile"]["by_cell"][c]["mean_width"]
main_rows = []
for c in "012345":
    blk = n3 if c in "012" else large
    outer = "ball_outer_bb" if c in "012" else "ball_outer_region"
    r = wa[c]
    main_rows.append(rf"{c} & {cells_meta[c]} & {f4(r['conservative'])[1:]} & {f4(r['sharp'])[1:]} & {f4(r['region_conservative'])[1:]} & {f4(prof(c))[1:]} & "
                     rf"{f4(w(blk, c, 'ball_inner'))[1:]} & {f4(w(blk, c, outer))[1:]} & {r['gain_region_conservative_vs_sharp']:.2f} & {r['gain_region_conservative_vs_conservative']:.2f}\\")
r = wa["pooled"]
prof_pooled = sum(prof(c) for c in "012345") / 6
main_rows.append(r"\midrule")
main_rows.append(rf"Pooled & & {f4(r['conservative'])[1:]} & {f4(r['sharp'])[1:]} & {f4(r['region_conservative'])[1:]} & {f4(prof_pooled)[1:]} & -- & -- & {r['gain_region_conservative_vs_sharp']:.2f} & {r['gain_region_conservative_vs_conservative']:.2f}\\")
g3 = sorted(wa[c]["gain_region_conservative_vs_sharp"] for c in "012")
old_cov = sorted(fc[n]["by_box"]["plugin"]["coverage"] for n in ("3", "12", "30"))
new_cov = sorted(fc[n]["by_box"]["conservative"]["coverage"] for n in ("3", "12", "30"))
main = rf"""\section{{Computational evaluation}}\label{{sec:experiments}}
We compare the methods on a matched synthetic panel. Six conditions (cells 0--5) vary target count (3, 12 or 30), intervention and source-noise SD (0.05 or 0.20), each with five fixed systems and 200 noisy observations per system; every method predicts the same two targets from the same 6,000 observation vectors. \emph{{Conservative propagation}} combines the extreme shifts of Theorem~\ref{{thm:shift}} with the extreme source fractions, $[T_{{r_L}}(l_i),T_{{r_U}}(u_i)]$, though they may need different models; \emph{{sharp}} bounds apply Theorem~\ref{{thm:target}} to the same Bonferroni rectangle; the \emph{{region}} is that of Section~\ref{{sec:region}} with one shape fixed across all conditions ($z_T/z_O=0.6$ and $R=0.7\sqrt{{\chi^2_n(.95)}}$ before scaling) and the conservative calibration of Proposition~\ref{{prop:conservative}}; \emph{{profile likelihood}} \citep{{kreutz2012}} locally optimizes the response over the likelihood ball $\|e\|_2^2\le\chi^2_1(.975)$, separately per target. Table~\ref{{tab:region}} gives mean widths. Appendix~\ref{{app:design}} gives the settings and Appendix~\ref{{app:additional}} the full results for the region, the Gaussian ball and the region's relaxations.

\begin{{table*}}[t]\centering\small
\begin{{tabular}}{{@{{}}rrrrrrrrrr@{{}}}}\toprule
 & & & & & & \multicolumn{{2}}{{c}}{{0.95 ball}} & \multicolumn{{2}}{{c}}{{Region gain over (\%)}}\\
Cell & $n$/$\sigma$ & Cons. & Sharp & Region & Profile & lower & upper & sharp & cons.\\\midrule
{chr(10).join(main_rows)}
\bottomrule\end{{tabular}}
\caption{{Mean interval width over two targets on the matched panel, 1,000 observation vectors per cell, paired across methods: conservative propagation (Cons.), the sharp Bonferroni rectangle (Sharp), the jointly calibrated region with conservative calibration (Region), local profile likelihood (Profile) and the 0.95 Gaussian ball. For the ball the two columns bracket the exact projection at $n=3$; at $n=12$ and $30$ they are a lower bound from feasible points and an outer bound, and the ball is not pooled. Gains are ratios of mean widths from unrounded values. All values are float64 results on synthetic observations.}}\label{{tab:region}}
\end{{table*}}

\paragraph{{Sharp bounds against conservative propagation.}}
Over all 6,000 response vectors, the ratio of pooled mean widths is 4.90\% lower for sharp bounds than for conservative propagation, with every vector covered. Per-condition reductions are 0.60, 0.90, 0.00, 1.32, 1.80 and 12.73\% (cells 0--5), and 1.19\% pooled without cell 5 (Figure~\ref{{fig:comparison}}); on this panel, tightening occurred only for targets whose abundance increased. Appendix~\ref{{app:response}} gives the exact condition for improvement; abundance direction alone does not determine it in general. A target--threshold decision is \emph{{determinate}} when the whole interval lies on one side of the threshold. At three thresholds, sharp bounds turn 544 of conservative propagation's abstentions among 36,000 opportunities into determinate decisions, all correct, with none lost or reversed; these paired opportunities are not independent trials.

\paragraph{{The calibrated region.}}
With the conservative calibration, pooled mean width falls from ${f4(r['sharp'])}$ to ${f4(r['region_conservative'])}$, {r['gain_region_conservative_vs_sharp']:.2f}\% below the sharp rectangle and {r['gain_region_conservative_vs_conservative']:.2f}\% below conservative propagation. The gain is largest at high $n$ and high noise, {wa['4']['gain_region_conservative_vs_sharp']:.2f}\% and {wa['5']['gain_region_conservative_vs_sharp']:.2f}\% at $n=12$ and $30$ with $\sigma=.2$, and smallest in the three $n=3$ conditions, {g3[0]:.2f}--{g3[2]:.2f}\%. Determinate decisions rise from {sharp_determinate_pct:.2f}\% for the sharp bounds to {dec[('pooled', 'region_conservative')]['determinate_pct']:.2f}\%, with no false decision in {intc(tr['opportunities'])} opportunities, and joint coverage is 1.000 in every condition. The region costs one extra scalar bisection per root solve. In single-threaded timings with the plug-in calibration, which differs from the conservative one only in the constant $\widehat\kappa$, it took 0.099\,s per observation against 0.004\,s for the sharp bounds, about 24 times (Appendix~\ref{{app:regiontiming}}). With the plug-in calibration the pooled gain over sharp is {r['gain_region_plugin_vs_sharp']:.2f}\%, but its estimated source coverage on fresh draws is {old_cov[0]:.4f}--{old_cov[2]:.4f}, against {new_cov[0]:.4f}--{new_cov[2]:.4f} for the conservative calibration (Appendix~\ref{{app:add-cal}}).

\paragraph{{Other confidence regions.}}
The full Gaussian ball $\|e\|_2^2\le\chi^2_n(0.95)$ has simultaneous source coverage exactly 0.95, the level of the rectangle and the region. At $n=3$ we bracket its projection numerically, with a branch-and-bound search that applies Theorem~\ref{{thm:target}} to sub-boxes for the outer bound and feasible points for the inner bound; at $n=12$ and $30$ we report a lower bound from feasible points and an outer bound (Appendix~\ref{{app:add-ball}}). The ball is wider than the sharp rectangle in every condition: {abs(pooled_n3('ball_outer_bb')['gain_vs_reference']):.2f}\% wider pooled at $n=3$, and at $n=12$ and $30$ its lower bound already exceeds the sharp width on all {intc(pooled_verdicts['wider'])} vector--target pairs. The exact independent rectangle is only {row(rect, 'pooled', 'rect_indep')['gain_vs_reference']:.2f}\% narrower than Bonferroni, so the union bound is not what makes the rectangle wide. Profile likelihood uses a much smaller ball, which contains all twelve source errors of cell~4 with probability only 4.28\% (Figure~\ref{{fig:regions}}); low source coverage does not by itself imply low response coverage, and on the panel profile intervals cover 5,994 of 6,000 response vectors with pooled mean width 17.54\% below sharp. Narrowing only cell~4's scale interval from $[10^{{-4}},100]$ to the point $a/S=0.1$, where $S=\sum_jx_j$, lowers profile response coverage to 0.933 (Wilson interval [0.916, 0.947]; \citealp{{wilson1927}}), with 9 false decisions in 6{{,}}000, against 1.000 and none for the sharp bounds and 0.999 and one for the region with the plug-in calibration (Appendix Table~\ref{{tab:scale}}). The shortfall reflects this implementation, which combines local optimization with an asymptotic $\chi^2_1$ reference, and cannot be attributed to the cutoff alone.

\paragraph{{Where the region's interval loses width.}}
Three relaxations separate the reported interval from the exact extrema over $\mathcal Q$: replacing $\mathcal Q$ by the product superset $\mathcal Q_i$, bounding the coupled envelope by its Lagrangian dual, and padding the cellwise maxima. On {C['vectors']} observation vectors at $n=3$ we bracketed the exact extrema over $\mathcal Q$ and over $\mathcal Q_i$ to $10^{{-9}}$ and evaluated the dual without padding (Appendix~\ref{{app:add-relax}}). The superset step costs a median of ${sci(cq['i_Q -> ii_Qi']['median'])}$ in width ({cq['i_Q -> ii_Qi']['median_pct']:.2f}\% of the interval), the dual differs from the bracketed $\mathcal Q_i$ extrema by at most ${sci(dual['max_abs'], 1)}$, and the padding costs a median of ${sci(cq['iii_dual -> iv_padded']['median'])}$ ({cq['iii_dual -> iv_padded']['median_pct']:.3f}\%); the superset step is the largest of the three. The exact extrema over $\mathcal Q$ are narrower than the sharp rectangle on all {cq['Q_beats_sharp']} of {cq['targets']} vector--target pairs, and the relaxations give up a median of {100 * cq['share_given_up']['median']:.1f}\% of that advantage. At larger $n$ a multistart reference prices only the dual and the padding (Appendix Table~\ref{{tab:gap}}).

\paragraph{{Sharpness does not rely on optimizer success.}}
A general-purpose optimizer over the same rectangle can report success yet miss the proved endpoint by up to 0.000126; on the panel this changes none of the 18,000 threshold decisions in the three $n=3$ cells. It also fails to converge in 67 of 36,000 starts (Appendices~\ref{{app:results}}, \ref{{app:profile}} and \ref{{app:new-decisions}}).
"""

# ------------------------------------------------------------- appendix
cal_rows = []
for n in ("3", "12", "30"):
    c, f = cal["per_n"][n], fc[n]["by_box"]
    cal_rows.append(rf"{n} & {c['kappa_plugin']:.4f} & {c['kappa_conservative']:.4f} & {c['inflation_pct']:.3f} & {c['zT_plugin']:.4f} & {c['zT_conservative']:.4f} & "
                    rf"{f['plugin']['coverage']:.6f} & {f['conservative']['coverage']:.6f}\\")
width_rows = []
for c in ["0", "1", "2", "3", "4", "5", "pooled"]:
    r = wa[c]
    name = "Pooled" if c == "pooled" else c
    width_rows.append(rf"{name} & {f4(r['conservative'])} & {f4(r['sharp'])} & {f4(r['region_plugin'])} & {f4(r['region_conservative'])} & "
                      rf"{r['gain_region_plugin_vs_sharp']:.2f} & {r['gain_region_conservative_vs_sharp']:.2f} & {r['gain_region_plugin_vs_conservative']:.2f} & {r['gain_region_conservative_vs_conservative']:.2f}\\")
ball3_rows = []
for c in ["0", "1", "2", "pooled"]:
    name = "Pooled" if c == "pooled" else c
    g = lambda arm: (row(n3, c, arm)["mean_width"])
    ball3_rows.append(rf"{name} & {f4(g('sharp'))} & {f4(g('rect_indep'))} & {f4(g('region'))} & {f4(g('region_conservative'))} & {f4(g('profile'))} & "
                      rf"{g('ball_inner'):.6f} & {g('ball_outer_bb'):.6f} & {abs(row(n3, c, 'ball_outer_bb')['gain_vs_reference']):.2f}\\")
ballN_rows = []
for c in ["3", "4", "5", "pooled"]:
    name = "Pooled" if c == "pooled" else c
    g = lambda arm: (row(large, c, arm)["mean_width"])
    vv = large["verdicts"]["pooled"] if c == "pooled" else large["verdicts"]["per_cell"][c]
    ballN_rows.append(rf"{name} & {f4(g('sharp'))} & {f4(g('region'))} & {f4(g('region_conservative'))} & {f4(g('ball_inner'))} & {f4(g('ball_outer_region'))} & "
                      rf"{abs(row(large, c, 'ball_inner')['gain_vs_reference']):.2f} & {abs(row(large, c, 'ball_outer_region')['gain_vs_reference']):.2f} & {intc(vv['wider'])}/{intc(vv['pairs'])}\\")
relax_rows = []
for rule, label in (("plugin", "Plug-in"), ("conservative", "Conservative")):
    s = C["by_rule"][rule]
    for key, name in (("i_Q -> ii_Qi", r"$\mathcal Q\to\mathcal Q_i$"), ("ii_Qi -> iii_dual", r"$\mathcal Q_i\to$ dual"), ("iii_dual -> iv_padded", r"dual $\to$ padded")):
        relax_rows.append(rf"{label} & {name} & ${sci(s[key]['min'])}$ & ${sci(s[key]['median'])}$ & ${sci(s[key]['max'])}$ & {s[key]['median_pct']:.3f}\\")
rt = n3["ball_runtime"]["pooled"]
app = rf"""\section{{Calibration comparison, Gaussian ball and relaxation analysis}}\label{{app:additional}}
This appendix gives the details of three analyses of Section~\ref{{sec:experiments}}: the comparison of the conservative and the plug-in calibration of the region, the Gaussian ball at the matched level, and the width added by each relaxation of the region. All three use the matched panel of Appendix~\ref{{app:design}}: the same systems, the same 6,000 observation vectors, and the same two requested targets and thresholds. Guarantees in real arithmetic, float64 numerical results and Monte Carlo estimates are labelled as such.

\subsection{{Conservative calibration of the region}}\label{{app:add-cal}}
\begin{{proof}}[Proof of Proposition~\ref{{prop:conservative}}]
The gauge $\nu$ is the maximum of three functions of $e$, each with a continuous distribution, so $F$ is continuous and there is $t^*$ with $F(t^*)=p$. Since $F$ is nondecreasing, $F(\widehat\kappa_c)<p$ forces $\widehat\kappa_c<t^*$, that is, at least $k$ of the $\nu_i$ lie below $t^*$. The number of $\nu_i$ below $t^*$ is $\mathrm{{Bin}}(m,p)$, so $\Pr[F(\widehat\kappa_c)<p]\le\Pr[\mathrm{{Bin}}(m,p)\ge k]\le\eta$. For the expectation, the $F(\nu_i)$ are independent uniform variables and $F(\widehat\kappa_c)$ is their $k$-th order statistic, which has a $\mathrm{{Beta}}(k,m-k+1)$ distribution with mean $k/(m+1)$.
\end{{proof}}
Conditional on the event $F(\widehat\kappa_c)\ge p$, a fresh error vector, independent of the calibration draws, lies in the region with probability at least $p$, and the coverage statements of Proposition~\ref{{thm:report}} hold with $1-\alpha_S$ replaced by $p$. The calibrations for $n=3$, $12$ and $30$ each fail with probability at most $\eta$, so by the union bound all three hold together with probability at least $1-3\eta$; no independence between them is needed. One region shape is used throughout, so no correction across shapes arises. These are statements in real arithmetic.

We take $m={intc(m)}$, the same draws as the plug-in calibration, $p={p}$ and $\eta=10^{{-4}}$. The smallest $k$ with $\Pr[\mathrm{{Bin}}(m,p)\ge k]\le\eta$ is $k={intc(k)}$ (the tail at this $k$ is ${sci(cal['per_n']['3']['tail_at_k'])}$), so $k/m={cal['per_n']['3']['k_over_m']:.6f}$ and $k/(m+1)={k / (m + 1):.6f}$. Table~\ref{{tab:add-cal}} gives the resulting scalings. Source coverage is estimated on {intc(fc['3']['draws'])} fresh draws per $n$ from a stream disjoint from the calibration draws and from the panel; the standard error is ${sci(fc['3']['by_box']['plugin']['se'], 1)}$.

\begin{{table}}[!htbp]\centering
\begin{{tabular}}{{@{{}}rrrrrrrr@{{}}}}\toprule
 & \multicolumn{{2}}{{c}}{{Scaling $\kappa$}} & & \multicolumn{{2}}{{c}}{{Target half-width $z_T$}} & \multicolumn{{2}}{{c}}{{Estimated source coverage}}\\
$n$ & plug-in & conservative & increase (\%) & plug-in & conservative & plug-in & conservative\\\midrule
{chr(10).join(cal_rows)}
\bottomrule\end{{tabular}}
\caption{{Plug-in calibration and conservative calibration ($k={intc(k)}$ of $m={intc(m)}$). Scalings and half-widths are float64 results; coverage is a Monte Carlo estimate on {intc(fc['3']['draws'])} fresh draws per $n$.}}\label{{tab:add-cal}}
\end{{table}}

\begin{{table}}[!htbp]\centering
\begin{{tabular}}{{@{{}}lrrrrrrrr@{{}}}}\toprule
 & & & \multicolumn{{2}}{{c}}{{Region width}} & \multicolumn{{2}}{{c}}{{Gain over sharp (\%)}} & \multicolumn{{2}}{{c}}{{Gain over cons.\ (\%)}}\\
Cell & Cons. & Sharp & plug-in & conservative & plug-in & conservative & plug-in & conservative\\\midrule
{chr(10).join(width_rows)}
\bottomrule\end{{tabular}}
\caption{{Mean interval width on the matched panel with the plug-in and the conservative calibration, 1,000 observation vectors per cell. Cons.: conservative propagation. Gains are ratios of mean widths from unrounded values.}}\label{{tab:add-widths}}
\end{{table}}

With the conservative calibration, joint response coverage is 1.000 in every cell and no false decision occurs in {intc(tr['opportunities'])} opportunities. Determinate decisions are {dec[('pooled', 'region_conservative')]['determinate_pct']:.2f}\% against {dec[('pooled', 'region')]['determinate_pct']:.2f}\% for the plug-in calibration: {tr['lost']} are lost, {tr['gained']} gained and {tr['reversed']} reversed. The scaling is computed once, before any observation is processed, and the computation per observation is the same for both calibrations.

\subsection{{The Gaussian ball at the matched level}}\label{{app:add-ball}}
The ball is $\{{e:\|e\|_2^2\le\chi^2_n(0.95)\}}$, with radius {R['3']:.4f}, {R['12']:.4f} and {R['30']:.4f} at $n=3$, $12$ and $30$. Its source coverage is exactly 0.95. For a fixed source the response is monotone in the scale, so only the two scale endpoints are searched.

\paragraph{{Bracketing the projection at $n=3$.}}
An inner bound comes from feasible points: a grid of 20,000 points in the ball plus the six axis points, each evaluated at both scale endpoints, followed by local refinement from the best grid point and ten random starts; every refined point is re-evaluated before it is accepted. An outer bound comes from branch and bound over boxes in the error space. A box in $e$ is a rectangle in $q$, so Theorem~\ref{{thm:target}} gives the exact response range over the box, which bounds the range over the part of the box inside the ball. Boxes that cannot meet the ball are discarded, each box is first shrunk to the smallest box containing its intersection with the ball, and the search is best-first with bisection of the widest coordinate. A search stops when outer and inner bounds are within ${sci(gap['tolerance'], 0)}$ or after {gap['max_boxes'] - 1:,} box evaluations. Of the {intc(gap['endpoints'])} endpoint searches, {intc(gap['at_tolerance'])} reached the tolerance and the rest stopped at the limit on box evaluations; the largest remaining gap is ${sci(gap['max_gap'])}$ and the median ${sci(gap['median_gap'])}$. No feasible value fell outside an outer bound. The outer bound is a float64 evaluation of a bound that is valid in real arithmetic; it is not a rigorous interval-arithmetic enclosure.

\begin{{table}}[!htbp]\centering
\begin{{tabular}}{{@{{}}lrrrrrrrr@{{}}}}\toprule
 & & Indep. & \multicolumn{{2}}{{c}}{{Region}} & & \multicolumn{{2}}{{c}}{{Ball projection}} & Ball wider\\
Cell & Sharp & rect. & plug-in & conservative & Profile & inner & outer & than sharp (\%)\\\midrule
{chr(10).join(ball3_rows)}
\bottomrule\end{{tabular}}
\caption{{Mean interval width at $n=3$, 1,000 observation vectors per cell. Indep.\ rect.: exact independent rectangle. The inner and outer columns bracket the exact projection of the 0.95 ball. Every method covers every response vector jointly.}}\label{{tab:add-ball3}}
\end{{table}}

Table~\ref{{tab:add-ball3}} gives the widths. The paired difference between the ball's outer bracket and the sharp rectangle is ${jb['mean']:+.6f}$, with a 95\% interval of $[{jb['lo']:+.6f},{jb['hi']:+.6f}]$ from {jb['resamples']:,} resamples of whole observation vectors within systems. Cells 0 and 1 share systems and standardized noise, so their vectors are resampled jointly, with the same replicate indices; cell 2 is resampled separately. The interval is conditional on the five systems of each cell. Of {intc(n3['decision_transfer_vs_reference']['ball_outer_bb']['opportunities'])} threshold decisions, the ball loses {n3['decision_transfer_vs_reference']['ball_outer_bb']['lost']} that the sharp rectangle makes and gains {n3['decision_transfer_vs_reference']['ball_outer_bb']['gained']}.

\paragraph{{Bounds at $n=12$ and $30$.}}
At $n=12$ and $30$ we do not run branch and bound; the ball is bounded from both sides without a tight bracket. A lower bound on its width uses feasible points only: the two points at distance $R_n$ along the requested target's axis, and ten local starts per endpoint. An outer bound applies the region's product superset and dual bound with the three region parameters all set to the ball radius, so that the coordinate slabs are inactive. Table~\ref{{tab:add-ballN}} reports both. The lower bound exceeds the sharp width on every vector--target pair.

\begin{{table}}[!htbp]\centering
\begin{{tabular}}{{@{{}}lrrrrrrrr@{{}}}}\toprule
 & & \multicolumn{{2}}{{c}}{{Region}} & \multicolumn{{2}}{{c}}{{Ball}} & \multicolumn{{2}}{{c}}{{Ball wider than sharp (\%)}} & Pairs with lower\\
Cell & Sharp & plug-in & conservative & lower & outer & lower & outer & bound above sharp\\\midrule
{chr(10).join(ballN_rows)}
\bottomrule\end{{tabular}}
\caption{{Mean interval width at $n=12$ (cells 3 and 4) and $n=30$ (cell 5), 1,000 observation vectors per cell. Ball lower: a lower bound on the width of the 0.95 ball's projection from feasible points. Ball outer: an outer bound. The exact projection lies between the two.}}\label{{tab:add-ballN}}
\end{{table}}

\paragraph{{Fixed scale.}}
With the scale of cell 4 fixed at its true value $a/S=0.1$, the setting of Table~\ref{{tab:scale}}, the ball covers all 1,000 response vectors and its mean width lies between ${f4(pooled_fixed('ball_inner')['mean_width'])}$ and ${f4(pooled_fixed('ball_outer_region')['mean_width'])}$ against ${f4(pooled_fixed('sharp')['mean_width'])}$ for the sharp rectangle, that is, {abs(pooled_fixed('ball_inner')['gain_vs_reference']):.2f}\% to {abs(pooled_fixed('ball_outer_region')['gain_vs_reference']):.2f}\% wider.

\paragraph{{Exact independent rectangle.}}
Under independent errors the rectangle with half-width $\Phi^{{-1}}((1+0.95^{{1/n}})/2)$ has source coverage exactly 0.95; the half-widths are {rect['z_per_n']['3']:.4f}, {rect['z_per_n']['12']:.4f} and {rect['z_per_n']['30']:.4f} against {rect['bonferroni_z_per_n']['3']:.4f}, {rect['bonferroni_z_per_n']['12']:.4f} and {rect['bonferroni_z_per_n']['30']:.4f} for Bonferroni. With sharp propagation it is {row(rect, 'pooled', 'rect_indep')['gain_vs_reference']:.2f}\% narrower than the Bonferroni rectangle pooled over the panel and gains {rect['decision_transfer_vs_reference']['rect_indep']['gained']} of {intc(rect['decision_transfer_vs_reference']['rect_indep']['opportunities'])} threshold decisions. The union bound is therefore not what makes the rectangle wide.

\subsection{{Width added by each relaxation of the region at $n=3$}}\label{{app:add-relax}}
The analysis uses the first observation vector of the first four systems of each of cells 0, 1 and 2, {C['vectors']} vectors in all, with both requested targets and both endpoints, under the plug-in and the conservative calibration. For each endpoint four quantities are computed: the extremum over $\mathcal Q$ with no pinning, by the branch and bound of Appendix~\ref{{app:add-ball}} with boxes discarded when they cannot meet $\mathcal Q$; the extremum over the product superset $\mathcal Q_i$ of Proposition~\ref{{prop:pin}}, with the target pinned, by branch and bound over the competitor block; the dual of Remark~\ref{{rem:dual}} with every inner maximum solved to $10^{{-10}}$ and no padding; and the implemented padded dual. All {opt['searches']} branch-and-bound searches reached a tolerance of ${sci(opt['tolerance'], 0)}$ within {intc(opt['max_boxes'])} box evaluations. At every endpoint the four quantities are nested up to the solver tolerances: $10^{{-9}}$ for each bracketed extremum and $10^{{-10}}$ for the inner maxima of the dual.

\begin{{table}}[!htbp]\centering
\begin{{tabular}}{{@{{}}llrrrr@{{}}}}\toprule
Calibration & Step & Minimum & Median & Maximum & Median, \% of width\\\midrule
{chr(10).join(relax_rows)}
\bottomrule\end{{tabular}}
\caption{{Width added by each relaxation of the region on the {C['vectors']} observation vectors ({cp['targets']} vector--target pairs per calibration). A width combines two bracketed endpoints, each known to $10^{{-9}}$, so width differences down to $-2\times10^{{-9}}$ are within the solver tolerance.}}\label{{tab:add-relax}}
\end{{table}}

Table~\ref{{tab:add-relax}} gives the width added at each step. Endpoint by endpoint, the dual differs from the bracketed $\mathcal Q_i$ extrema by at most ${sci(dual['max_abs'], 1)}$: at {dual['small']} of the {dual['n']} endpoints the difference is at most $10^{{-8}}$, and at the other {dual['large']}, all lower endpoints in cell 1, the dual lies outside the bracket by ${sci(dual['large_min'], 1)}$ to ${sci(dual['max_abs'], 1)}$. Proposition~\ref{{prop:gap}} gives a zero step under concavity; these {dual['large']} differences may be a duality gap or the tolerance of the dual solve, and the analysis does not distinguish the two. With the plug-in calibration the mean widths are {cp['total_width_Q']:.6f} for the exact extrema over $\mathcal Q$, {cp['total_width_padded']:.6f} for the reported interval and {cp['total_width_sharp']:.6f} for the sharp rectangle; $\mathcal Q$ is narrower than sharp on {cp['Q_beats_sharp']} of {cp['targets']} pairs and so is the reported interval. The three relaxations give up {100 * cp['share_given_up']['median']:.1f}\% of the attainable advantage over sharp at the median (range {100 * cp['share_given_up']['min']:.1f}--{100 * cp['share_given_up']['max']:.1f}\%) with the plug-in calibration and {100 * cq['share_given_up']['median']:.1f}\% ({100 * cq['share_given_up']['min']:.1f}--{100 * cq['share_given_up']['max']:.1f}\%) with the conservative one. The multistart comparison of Table~\ref{{tab:gap}} measured only the dual and the padding on $\mathcal Q_i$; the present analysis adds the superset step, which is the largest.
"""

OUT.mkdir(exist_ok=True)
(OUT / "additional_main.tex").write_text(main, encoding="utf-8")
(OUT / "additional_appendix.tex").write_text(app, encoding="utf-8")
print("wrote tables/additional_main.tex", len(main), "chars; "
      "tables/additional_appendix.tex", len(app), "chars")
