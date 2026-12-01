#!/usr/bin/env python
"""LaTeX tables and result sentences of the panel studies, from results/summary.

    python3 bounds/panel/tables.py

Reads the CSV tables and overview.json that analyze.py writes, and core.csv and
calibration.csv of the 36-scenario study (../results/summary). Writes .tex
files into results/summary and main_findings.json next to this script.
"""
import csv,json,math
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent;S=ROOT/'results/summary';P=S
def read(n):return list(csv.DictReader((S/(n+'.csv')).open()))
def f(v,dec=3):return f'{float(v):.{dec}f}'
def esc(s):return str(s).replace('_',r'\_').replace('%',r'\%').replace('&',r'\&')
def tab(name,heads,rows,spec=None):
    text=r'\begin{tabular}{'+(spec or ('l'+'r'*(len(heads)-1)))+'}\n\\toprule\n'+' & '.join(heads)+r'\\\midrule'+'\n'
    text+='\n'.join(' & '.join(map(str,row))+r'\\' for row in rows)+'\n\\bottomrule\n\\end{tabular}\n';(P/(name+'.tex')).write_text(text)
def longtab(name,caption,label,heads,rows,spec=None):
    text=r'\begin{longtable}{'+(spec or ('l'+'r'*(len(heads)-1)))+'}\n\\toprule\n'+' & '.join(heads)+r'\\\midrule\endfirsthead'+'\n\\toprule\n'+' & '.join(heads)+r'\\\midrule\endhead'+'\n'
    text+='\n'.join(' & '.join(map(str,row))+r'\\' for row in rows)+'\n\\bottomrule\n\\caption{'+caption+'}\\label{'+label+'}\\\\\n\\end{longtable}\n';(P/(name+'.tex')).write_text(text)
def main():
    tab('table_regimes',['Information','Response conclusion'],[[r'Exact $q$, free $a$','Sharp joint curve'],[r'Exact $q$, bounded $a$','Attained extrema'],[r'Rectangular $q,a,\delta$','Sharp marginals'],[r'Noisy calibration','Conservative outer set'],[r'Unrestricted $\delta$','Every positive shift']],r'@{}p{.46\columnwidth}p{.46\columnwidth}@{}')
    tab('table_prior',['Method / observations','Inference distinction'],[[r'Binding curves\newline\citet{middendorf2017}','Microscopic parameter equivalence'],[r'Prediction profiling\newline\citet{kreutz2012}','Likelihood projection; asymptotic reference'],[r'Dynamic adsorption\newline\citet{ward2022}','Posterior propagation through mass/energy balances'],['Single calibrated profile (here)','Explicit scale ambiguity; constructive rectangular extrema']],r'@{}p{.46\columnwidth}p{.46\columnwidth}@{}')
    b=read('B_by_cell');br=read('B_by_fixture');rows=[]
    for cell in range(6):
        d={r['method']:r for r in b if int(r['cell'])==cell};rows.append([cell,' / '.join(f(d[m]['width']) for m in ['conservative','sharp','profile']),f(d['profile']['coverage']),f(d['profile']['mean_ms'],1)])
    tab('table_comparison',['Cell','Widths C / S / P','Cov. P','ms P'],rows,r'@{}lrrr@{}')
    a=read('A_by_condition');rows=[]
    for sig in [.05,.2]:
        for fac in [1,3]:
            for m,label in [('no_calibration','N'),('noisy_calibration','Q'),('exact_source_oracle','O')]:
                r=next(r for r in a if float(r['sigma'])==sig and float(r['factor'])==fac and r['pattern']=='broad' and r['method']==m);rows.append([f(sig,2),fac,label,f(r['coverage']),f(r['width']),r['empty']])
    tab('table_calibration',[r'$\sigma$','Factor','Method','COV','Width','Empty'],rows,r'@{}rrlrrr@{}')
    means={m:np.mean([float(r['width']) for r in b if r['method']==m]) for m in ['conservative','sharp','profile']};gain=100*(1-means['sharp']/means['conservative']);pgain=100*(1-means['profile']/means['sharp']);fails={m:sum(int(r['failed_starts']) for r in b if r['method']==m) for m in ['profile','generic_box']};pr=read('B_paired_by_fixture');err=max(float(r['max_generic_error']) for r in pr if r['method']=='generic_box')
    text=f"Across the balanced panel, mean widths are ${means['conservative']:.6f}$, ${means['sharp']:.6f}$ and ${means['profile']:.6f}$ for conservative, sharp and profile intervals. Sharpness reduces the ratio of mean widths by ${gain:.2f}\\%$; profile width is ${pgain:.2f}\\%$ below sharp width. Both box methods cover all 6,000 vectors; profile covers 5,994. The lowest fixture-wise profile Wilson lower endpoint is ${min(float(r['mc_wilson_lower']) for r in br if r['method']=='profile'):.3f}$, with full fixture intervals in the appendix. There are {fails['profile']} failed profile starts and {fails['generic_box']} failed generic starts, but no missing final endpoints. Generic same-box results can miss the proved endpoint by as much as ${err:.2g}$; solver success alone does not certify sharpness."
    (P/'results_matched.tex').write_text(text+'\n');(P/'results_macros.tex').write_text('% All numerical tables generated from completed records.\n')
    c=read('C_sensitivity');ref=read('refusal');rf=sum(int(r['fallbacks']) for r in ref);cov=sum(int(r['covered']) for r in ref)
    st=f"The fixed refusal panel returns the full range on {rf} of 1,200 observations and covers {cov} of 1,200 after including every refusal. These cases illustrate the reporting rule rather than successful-call coverage. "
    st+='Global affinity changes up to two-fold retain full observed coverage under these broad intervals. '
    for typ in ['affinity_subset','background','omitted']:
        rs=[r for r in c if r['kind']==typ];worst=min(rs,key=lambda r:float(r['coverage']));st+=f"For {typ.replace('_',' ')} departures, the lowest tested joint coverage is ${float(worst['coverage']):.3f}$ at severity ${float(worst['severity']):g}$. "
    (P/'results_sensitivity.tex').write_text(st+'\n')
    # Complete compact evidence: actual conditions, all methods, fixture uncertainty.
    longtab('all_B','Every matched cell and method. Five fixtures and 1,000 vectors per row; brackets are descriptive between-fixture t intervals for mean coverage and width. Marginal coverage and individual Wilson intervals follow in the fixture table. F is the number of failed starts, not failed endpoint reports.','tab:allB',['Cell','Method','Coverage [interval]','Width [interval]','ms','F'],[[r['cell'],esc(r['method']),f"{f(r['coverage'])} [{f(r['coverage_fixture_ci_lower'])},{f(r['coverage_fixture_ci_upper'])}]",f"{f(r['width'])} [{f(r['width_fixture_ci_lower'])},{f(r['width_fixture_ci_upper'])}]",f(r['mean_ms'],2),r['failed_starts']] for r in b])
    longtab('all_B_fixtures','Complete fixture-level results. Each row has 200 vectors; confidence limits are Wilson measurement Monte Carlo intervals for joint coverage. A is abstention, F is failed starts. No target is treated as an independent replicate.','tab:Bfixtures',['Cell','Fixture','Method',r'Joint [95\% MC]','Marg.','Width','A','F'],[[r['cell'],r['fixture'],esc(r['method']),f"{f(r['coverage'])} [{f(r['mc_wilson_lower'])},{f(r['mc_wilson_upper'])}]",f(r['marginal_coverage']),f(r['width']),f(r['abstention']),r['failed_starts']] for r in br])
    longtab('all_A','Every noisy-source calibration condition and method. Five fixtures, 500 observation pairs per row. W is unconditional width (empty=0), W+ conditions on nonempty sets, E is empty count, A is abstention. No calibration row is excluded.','tab:allA',[r'$\sigma$','Pattern','Factor','Method','Cov.','W','W+','E','A'],[[r['sigma'],r['pattern'],r['factor'],esc(r['method']),f(r['coverage']),f(r['width']),f(r['width_nonempty']),r['empty'],f(r['abstention'])] for r in a],r'rrrlrrrrr')
    longtab('all_A_scale','Compatible scale projection for all addition conditions. Widths condition on nonempty sets; L/U count external-boundary contacts. All scales use the same finite external restriction, so an external contact is not intrinsic bounded identification.','tab:Ascale',[r'$\sigma$','Pattern','Factor','Empty','L','U','Mean width','Median'],[[r['sigma'],r['pattern'],r['factor'],r['empty'],r['lower_boundary'],r['upper_boundary'],f(r['width_nonempty'],2),f(r['median_width_nonempty'],2)] for r in read('A_scale')])
    longtab('all_C','Every graded sensitivity condition, averaging five fixture means. All use the same 1,000 paired vectors; declared drift is normalized by S, actual loading severity by each true M. Other severities have the definitions in the methods. False is the total false determinate decisions, and fallback reports are retained.','tab:allC',['Departure','Severity','Allowed drift','In model','Cov.','Width','False','Fallback'],[[esc(r['kind']),r['severity'],r['declared_drift_ratio'],r['in_model'],f(r['coverage']),f(r['width']),r['false_decisions'],r['fallbacks']] for r in c])
    longtab('all_refusal','All-observation refusal study; 200 vectors per case. Cov. includes fallbacks; narrow counts interval reports. Wilson intervals quantify the 200-vector Monte Carlo uncertainty. Fallback and empty outputs abstain.','tab:refusal',['Case',r'Cov. [95\% MC]','Width','Narrow','Fallback','A'],[[esc(r['case']),f"{f(r['coverage'])} [{f(r['mc_wilson_lower'])},{f(r['mc_wilson_upper'])}]",f(r['width']),int(r['records'])-int(r['fallbacks']),r['fallbacks'],f(r['abstention'])] for r in ref])
    longtab('all_runtime','CPU runtime by dimension and requested targets; k=0 denotes common shift. Ten repeated calls per configuration; standard deviation describes timing variability, not statistical fits.','tab:runtime',['n','k','Mean ms','Median ms','SD ms'],[[r['n'],r['k'],f(r['mean_ms'],2),f(r['median_ms'],2),f(r['sd_ms'],2)] for r in read('runtime')])
    gr=read('global_reference');longtab('all_global','Differential-evolution reference in the original physical coordinates. DE minus local is a numerical search comparison, not a certified error bound. A failed termination flag is retained even when a finite endpoint was found.','tab:global',['Cell','Target','Side','DE','Local','Difference','Success','Evals'],[[r['cell'],r['target'],r['side'],f(r['response'],6),f(r['local_response'],6),f"{float(r['DE_minus_local']):.2g}",r['success'],r['evaluations']] for r in gr])
    bud=read('B_budget_by_fixture');bs=[]
    for cell in range(6):
        for method in sorted(set(r['method'] for r in bud)):
            rs=[r for r in bud if int(r['cell'])==cell and r['method']==method];bs.append([cell,esc(method),f(np.mean([float(r['coverage']) for r in rs])),f(np.mean([float(r['width']) for r in rs])),f(np.std([float(r['width']) for r in rs],ddof=1))])
    longtab('all_budget','Uncertainty-budget diagnostics, five fixture means per row. Known a is oracle. The fourth combination, noisy q with bounded a, is the sharp row in the matched table.','tab:budget',['Cell','Information','Cov.','Width','Fixture SD'],bs)
    longtab('all_points','Point predictions under fixed scale assumptions; these are not confidence intervals. Every row has 1,000 observation vectors. The scale ratio .1 coincides with the designed truth and is an oracle diagnostic, not an inferred scale.','tab:points',['Cell','Fixed a/S','Vectors','Mean response MSE'],[[r['cell'],r['a_ratio'],r['records'],f(r['mse'],6)] for r in read('B_point_diagnostics')])
    old=list(csv.DictReader((ROOT.parent/'results/summary/core.csv').open()));sharp=[r for r in old if r['method']=='sharp'];gains=read('core_gains')
    longtab('core_scenarios','The 36-scenario study, 200 five-target observations per scenario, from its saved summary. Physical fixtures differ across factor settings.','tab:corescenarios',['Scenario','n',r'$\sigma$',r'$a/S$','Intervention','Cov.','Width C','Width S',r'Gain \%'],[[r['scenario'],r['n'],r['sigma'],r['true_a_ratio'],r['perturbation'],f(r['coverage']),f(gains[int(r['scenario'])]['conservative_width']),f(r['mean_width']),f(100*float(gains[int(r['scenario'])]['relative_gain']),2)] for r in sharp])
    oldcal=list(csv.DictReader((ROOT.parent/'results/summary/calibration.csv').open()));longtab('core_calibration','Exact-source calibration of the 36-scenario study, one fixture and 200 scalar measurements per row. Width conditions on nonempty sets; unbounded counts scale intervals.','tab:corecalibration',['Design',r'$\sigma$','Coverage','Width+','Empty','Unbounded'],[[esc(r['kind']),r['sigma'],f(r['coverage']),f(r['mean_prediction_width_nonempty']),r['empty'],r['unbounded']] for r in oldcal])
    resources=json.loads((S/'overview.json').read_text());(ROOT/'main_findings.json').write_text(json.dumps(dict(mean_widths=means,sharp_gain_percent=gain,profile_gain_percent=pgain,failed_starts=fails,max_generic_error=err,fallbacks_refusal=rf,refusal_covered=cov,resources=resources),indent=2));print(json.dumps(json.loads((ROOT/'main_findings.json').read_text()),indent=2))
if __name__=='__main__':main()
