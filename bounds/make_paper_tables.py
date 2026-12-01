"""LaTeX macros and tables of the 36-scenario study, from results/summary.

    python3 bounds/make_paper_tables.py

Reads summary.json and the CSV tables of bounds/results/summary and writes
results_macros.tex, results_macros.json and table_*.tex into the same folder.
The macro for the largest endpoint-witness error is read from WITNESSES and is
left out when that file is absent.
"""
from pathlib import Path
import json,csv,numpy as np
R=Path(__file__).resolve().parent;S=R/'results/summary';P=S;summary=json.loads((S/'summary.json').read_text())
WITNESSES=R/'benchmark/experiments/adversarial_verification.json'
def read(n):return list(csv.DictReader((S/n).open()))
def esc(s):return str(s).replace('_',r'\_').replace('%',r'\%')
mac={}
for r in summary['core']:
 k=r['method'].capitalize();mac[k+'Covered']=str(r['covered']);mac[k+'Width']=f"{r['mean_width']:.5f}";mac[k+'Millis']=f"{1000*r['mean_seconds']:.2f}"
mac['WidthReductionPercent']=f"{100*(1-summary['core'][1]['mean_width']/summary['core'][0]['mean_width']):.2f}"
if WITNESSES.exists():mac['WitnessError']=f"{json.loads(WITNESSES.read_text())['max_endpoint_error']:.2g}"
mac['NewFitCount']=str(summary['fit_counts']['constrained_optimizer_attempts']);mac['FailedFitCount']=str(summary['fit_counts']['failed_optimizer_attempts'])
mac['RecordCPU']=f"{sum(r['aggregate_record_cpu_s'] for r in summary['resources']):.2f}";mac['RecordWall']=f"{sum(r['aggregate_record_wall_s'] for r in summary['resources']):.2f}";mac['RecordedRSS']=f"{max(r['max_rss_kib'] for r in summary['resources'])/1024:.1f}"
plugins=read('plugins.csv')
for i,a in enumerate(['0.01','0.1','1']):mac[['PluginSmallMSE','PluginMediumMSE','PluginLargeMSE'][i]]=f"{np.mean([float(r['mean_mse']) for r in plugins if r['a_ratio']==a]):.5f}"
d=read('decisions.csv');sharp=[r for r in d if r['method']=='sharp'];mac['AbstentionPercent']=f"{100*np.mean([float(r['abstention_fraction']) for r in sharp]):.2f}";mac['FalseDecisionCount']=str(sum(int(r['any_false_replicates']) for r in sharp))
(P/'results_macros.tex').write_text('\n'.join('\\newcommand{\\'+k+'}{'+v+'}' for k,v in mac.items())+'\n')
(P/'results_macros.json').write_text(json.dumps({'macros':mac,'sources':['results/summary/summary.json','results/summary/plugins.csv','results/summary/decisions.csv']+(['benchmark/experiments/adversarial_verification.json'] if WITNESSES.exists() else [])},indent=2))
lines=[r'\begin{tabular}{lrrr}\toprule Method & Covered / 7200 & Width & ms\\\midrule']
for r in summary['core']:lines.append(f"{r['method'].capitalize()} & {r['covered']} & {r['mean_width']:.5f} & {1000*r['mean_seconds']:.2f}"+r'\\')
lines.append(r'\bottomrule\end{tabular}');(P/'table_core.tex').write_text('\n'.join(lines))
lines=[r'\begin{tabular}{lrrrr}\toprule Calibration & SD & Covered & Width & Unbounded\\\midrule']
for r in summary['calibration']:lines.append(f"{esc(r['kind'].replace('_','-'))} & {r['sigma']:.2f} & {r['covered']}/200 & {r['mean_prediction_width_nonempty']:.4f} & {r['unbounded']}"+r'\\')
lines.append(r'\bottomrule\end{tabular}');(P/'table_calibration.tex').write_text('\n'.join(lines))
lines=[r'\begin{tabular}{lrrrr}\toprule Comparison & $n$ & Covered & Width & Failed starts\\\midrule']
for r in summary['baselines']:lines.append(f"{r['kind'].capitalize()} & {3 if r['kind']=='generic' else 10} & {r['covered']}/{r['replicates']} & {r['mean_width']:.4f} & {r['failed_fit_attempts']}/{r['fit_attempts']}"+r'\\')
lines.append(r'\bottomrule\end{tabular}');(P/'table_baselines.tex').write_text('\n'.join(lines))
lines=[r'\begin{longtable}{rrrllrrrr}\toprule ID & $n$ & $\sigma$ & $a/S$ & Intervention & Sharp cov. & 95\% MC CI & Sharp width & Outer width\\\midrule\endhead']
core=read('core.csv')
for r in core:
 if r['method']!='sharp':continue
 c=next(t for t in core if t['scenario']==r['scenario'] and t['method']=='conservative')
 lines.append(f"{r['scenario']} & {r['n']} & {r['sigma']} & {r['true_a_ratio']} & {r['perturbation']} & {int(r['simultaneous_covered'])}/200 & [{float(r['coverage_ci_lower']):.3f},{float(r['coverage_ci_upper']):.3f}] & {float(r['mean_width']):.4f} & {float(c['mean_width']):.4f}"+r'\\')
lines.append(r'\bottomrule\end{longtable}');(P/'table_all_scenarios.tex').write_text('\n'.join(lines))
lines=[r'\begin{tabular}{llrrr}\toprule Type & Condition & Sharp coverage & 95\% MC CI & Width\\\midrule']
for r in read('sensitivity.csv'):
 if r['method']=='sharp':lines.append(f"{esc(r['kind'])} & {esc(r['condition'])} & {float(r['coverage']):.3f} & [{float(r['coverage_ci_lower']):.3f},{float(r['coverage_ci_upper']):.3f}] & {float(r['mean_width']):.4f}"+r'\\')
lines.append(r'\bottomrule\end{tabular}');(P/'table_sensitivity.tex').write_text('\n'.join(lines))
lines=[r'\begin{tabular}{lrrr}\toprule Run & Records & CPU s & Record wall s\\\midrule']
for r in summary['resources']:lines.append(f"{esc(r['run_id'])} & {r['records']} & {r['aggregate_record_cpu_s']:.3f} & {r['aggregate_record_wall_s']:.3f}"+r'\\')
lines.append(r'\bottomrule\end{tabular}');(P/'table_resources.tex').write_text('\n'.join(lines))
print(json.dumps(mac,indent=2))
