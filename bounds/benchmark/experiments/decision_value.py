#!/usr/bin/env python3
"""Threshold decisions that the saved interval reports support.

Usage, from the repository root:

    python3 bounds/benchmark/experiments/decision_value.py summarize
    python3 bounds/benchmark/experiments/decision_value.py extract

Nothing is recomputed: both steps only read saved interval endpoints and the
simulated true responses.

A report decides "above" a threshold t when its lower endpoint minus 1e-9 is at
least t, "below" when its upper endpoint plus 1e-9 is under t, and abstains
otherwise; empty and fallback reports always abstain. The thresholds are 0.25,
0.5 and 0.75. For a pair of methods on the same observation, every target and
threshold is one decision opportunity, and the script counts how the decision
changes from the first method ("before") to the second ("after"), and whether
decisions agree with the simulated truth.

summarize reads results/decision_inputs.jsonl.gz and writes

    results/decision_value_sharp.csv               conservative against sharp bounds, in the
                                                   36-scenario study (original36) and the
                                                   matched six-condition panel (matched6)
    results/decision_value_calibration_source.csv  calibration panel: source-only at the full
                                                   and at the split error budget, and the
                                                   calibrated rectangle
    results/decision_value_refinement.csv          rectangle and both source-only reports
                                                   against the refined interval, for the CPU
                                                   and GPU runs at every sub-box budget
    results/decision_value.json                    settings, record counts and the rows that
                                                   are not split by fixture or target group

Rows are per condition, per fixture within a condition (where the records
name a fixture), and (first file) overall;
the calibration files also split the targets into the measured calibration
target and the unmeasured ones. Rows that reuse the same observations (CPU and
GPU, successive budgets, conditions sharing noise draws) are never pooled.

extract rebuilds results/decision_inputs.jsonl.gz from the raw outputs of the
other studies: bounds/results/core/replicates.jsonl,
bounds/panel/results/B_full/replicates.jsonl and A_full/replicates.jsonl, and
the records in bounds/refinement/results/final/records and
bounds/refinement_gpu/results/final/records. It keeps, per observation, the
identifiers, the true responses and the endpoints of each method. It does
nothing if the file exists.
"""
import argparse, collections, csv, gzip, hashlib, json, math, os, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT/'results'
INPUT = OUT/'decision_inputs.jsonl.gz'
THRESHOLDS = [.25, .5, .75]
GUARD = 1e-9
COVERAGE_GUARD = 1e-8

def atomic(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(text)
    os.replace(temp,path)

def js(path, value):
    atomic(path,json.dumps(value,indent=2,sort_keys=True,allow_nan=False)+'\n')

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def minimal_method(m):
    keys=['method','status','lower','upper','elapsed_s','joint_covered','marginal_coverage','abstention','false_decisions','decision_count','decisions','simultaneous_covered','marginal_coverage_fraction']
    result={k:m[k] for k in keys if k in m}
    result.setdefault('status','interval')
    return result

def extract(args):
    if INPUT.exists():
        print(INPUT,'exists; remove it to extract again')
        return
    repo=pathlib.Path(args.repository).resolve()
    counts=collections.Counter();calibration={};skipped=collections.Counter()
    panel=json.loads((repo/'bounds/panel/configs/panel.json').read_text())
    core=json.loads((repo/'bounds/configs/core.json').read_text())
    assert panel['thresholds']==core['thresholds']==THRESHOLDS
    OUT.mkdir(parents=True,exist_ok=True)
    temp=INPUT.with_suffix(INPUT.suffix+'.tmp')
    with temp.open('wb') as raw,gzip.GzipFile(filename='',mode='wb',fileobj=raw,mtime=0,compresslevel=6) as gz:
        def put(v):
            counts[v['campaign']]+=1;gz.write((json.dumps(v,separators=(',',':'),sort_keys=True,allow_nan=False)+'\n').encode())
        for campaign,member in [('original36','bounds/results/core/replicates.jsonl'),('matched6','bounds/panel/results/B_full/replicates.jsonl'),('calibration_source','bounds/panel/results/A_full/replicates.jsonl')]:
            data=(repo/member).read_bytes()
            for line in data.splitlines():
                r=json.loads(line)
                if r['status']!='OK':skipped[campaign]+=1;continue
                v=r['values'];methods=[minimal_method(m) for m in v['methods'] if m['method'] in (['conservative','sharp'] if campaign!='calibration_source' else ['no_calibration','source_split_budget','noisy_calibration'])]
                keep=['fixture','family','replicate','scenario','cell','n','sigma','factor','pattern','cal_target','targets','truth','a_ratio','perturbation','noise_namespace']
                o={k:v[k] for k in keep if k in v};o.update(campaign=campaign,id=r['id'],methods=methods)
                if campaign=='matched6':o['condition']=panel['cells'][v['cell']]
                if campaign=='calibration_source':calibration[r['id']]=o
                put(o)
        # Both refinement runs use the settings and the true responses kept in bounds/refinement.
        cfg=json.loads((repo/'bounds/refinement/config.json').read_text())
        assert cfg['thresholds']==THRESHOLDS and cfg['decision_guard']==GUARD
        expected=set(cfg['final_replicates'])
        evals=json.loads((repo/'bounds/refinement/inputs/evaluation_only.json').read_text())
        for backend,folder in [('CPU','refinement'),('GPU','refinement_gpu')]:
            p=repo/'bounds'/folder
            for record in sorted((p/'results/final/records').glob('*.json')):
                r=json.loads(record.read_bytes())
                assert r['phase']=='final' and r['replicate'] in expected
                original=calibration[r['id']];assert original['truth']==evals[r['id']]['truth']
                baseline=next(m for m in original['methods'] if m['method']=='noisy_calibration')
                assert baseline['status']==r['baseline_status']
                if baseline['status']!='empty':assert max(abs(a-b) for k in ['lower','upper'] for a,b in zip(baseline[k],r['baseline_'+k]))<1e-8
                methods=[dict(m) for m in original['methods'] if m['method'] in ['no_calibration','source_split_budget']]
                methods += [dict(method='rectangle',status=r['baseline_status'],lower=r['baseline_lower'],upper=r['baseline_upper']),dict(method='refinement',status=r['status'],lower=r['lower'],upper=r['upper'])]
                o={k:r[k] for k in ['id','fixture','replicate','sigma','factor','cal_target','targets','budget']}
                o.update(campaign='calibration_'+backend,pattern='broad',truth=original['truth'],methods=methods,refinement_cumulative_cpu_s=r['cumulative_cpu_s'],refinement_incremental_cpu_s=r['incremental_cpu_s'],timing_is_amortized=backend=='GPU',stop_reason=r['stop_reason'],leaf_count=r['leaf_count'])
                if 'cumulative_amortized_wall_s' in r:o['refinement_cumulative_amortized_wall_s']=r['cumulative_amortized_wall_s']
                put(o)
    os.replace(temp,INPUT)
    print('Extracted',dict(counts),'| records skipped for a failed status',dict(skipped),'| bytes',INPUT.stat().st_size)

def decision(status,l,u,threshold):
    if status!='interval':return 0
    return 1 if l-GUARD>=threshold else -1 if u+GUARD<threshold else 0

def check_method(o,m):
    y=o['truth'];n=len(y)
    assert len(o['targets'])==n
    if m['status']=='interval':assert len(m['lower'])==len(m['upper'])==n and all(math.isfinite(x) for k in ['lower','upper'] for x in m[k]) and all(l<=u for l,u in zip(m['lower'],m['upper']))
    ds=[decision(m['status'],0 if m['lower'] is None else m['lower'][j],0 if m['upper'] is None else m['upper'][j],t) for j in range(n) for t in THRESHOLDS]
    false=sum(d!=0 and d!=(1 if yy>=t else -1) for d,(yy,t) in zip(ds,[(yy,t) for yy in y for t in THRESHOLDS]))
    if 'abstention' in m:assert abs(m['abstention']-ds.count(0)/len(ds))<1e-14
    if 'false_decisions' in m:assert false==m['false_decisions']
    if 'decision_count' in m:assert len(ds)==m['decision_count']
    for old in m.get('decisions',[]):
        t=old['threshold'];assert t in THRESHOLDS
        dd=[decision(m['status'],m['lower'][j],m['upper'][j],t) for j in range(n)]
        ff=sum(d!=0 and d!=(1 if yy>=t else -1) for d,yy in zip(dd,y))
        assert old['false_determinate']==ff and old['undetermined']==dd.count(0) and old['correct_determinate']==n-dd.count(0)-ff
    cover=[False]*n if m['status']=='empty' else [l-COVERAGE_GUARD<=yy<=u+COVERAGE_GUARD for l,u,yy in zip(m['lower'],m['upper'],y)]
    for key in ['joint_covered','simultaneous_covered']:
        if key in m:assert m[key]==all(cover)
    for key in ['marginal_coverage','marginal_coverage_fraction']:
        if key in m:assert abs(m[key]-sum(cover)/n)<1e-14

def pair(o,a,b,indices):
    z=collections.Counter(observations=1,target_observations=len(indices))
    # Width=0 for the empty report is an accounting convention; nonempty widths
    # are provided separately, and an empty report is never a successful decision.
    for prefix,m in [('before',a),('after',b)]:
        z[prefix+'_empty']=int(m['status']=='empty');z[prefix+'_fallback']=int(m['status']=='fallback')
        width=0. if m['status']=='empty' else sum(m['upper'][j]-m['lower'][j] for j in indices)/len(indices)
        z[prefix+'_width_sum']=width
        if m['status']!='empty':z[prefix+'_nonempty_width_sum']=width;z[prefix+'_nonempty_count']=1
        covered=[False]*len(indices) if m['status']=='empty' else [m['lower'][j]-COVERAGE_GUARD<=o['truth'][j]<=m['upper'][j]+COVERAGE_GUARD for j in indices]
        z[prefix+'_joint_covered']=int(all(covered));z[prefix+'_marginal_covered']=sum(covered)
    for j in indices:
        for t in THRESHOLDS:
            d=decision(a['status'],0 if a['lower'] is None else a['lower'][j],0 if a['upper'] is None else a['upper'][j],t)
            e=decision(b['status'],0 if b['lower'] is None else b['lower'][j],0 if b['upper'] is None else b['upper'][j],t)
            label={-1:'below',0:'abstain',1:'above'}
            truth=1 if o['truth'][j]>=t else -1
            z['decision_opportunities']+=1;z[f'transition_{label[d]}_to_{label[e]}']+=1
            z['before_determinate']+=d!=0;z['after_determinate']+=e!=0
            z['before_incorrect']+=d!=0 and d!=truth;z['after_incorrect']+=e!=0 and e!=truth
            z['newly_determinate']+=d==0 and e!=0
            z['newly_correct']+=d==0 and e==truth
            z['newly_incorrect']+=d==0 and e!=0 and e!=truth
            z['lost_determinate']+=d!=0 and e==0
            z['both_determinate_agree']+=d==e and d!=0
            z['opposite_decisions']+=d*e==-1
            z['both_abstain']+=d==e==0
    if 'elapsed_s' in a and 'elapsed_s' in b:
        z['historical_elapsed_pairs']=1;z['before_elapsed_s']=a['elapsed_s'];z['after_elapsed_s']=b['elapsed_s'];z['extra_elapsed_s']=b['elapsed_s']-a['elapsed_s']
    if b['method']=='refinement':
        z['refinement_cpu_records']=1;z['refinement_total_cpu_s']=o['refinement_cumulative_cpu_s']
    return z

def finish(meta,counts):
    d=dict(meta)|dict(counts);n=d['observations'];k=d['decision_opportunities'];nt=d['target_observations']
    for prefix in ['before','after']:
        d[prefix+'_mean_width']=counts[prefix+'_width_sum']/n
        ne=counts[prefix+'_nonempty_count'];d[prefix+'_mean_nonempty_width']=counts[prefix+'_nonempty_width_sum']/ne if ne else None
        d[prefix+'_joint_coverage_fraction']=counts[prefix+'_joint_covered']/n
        d[prefix+'_marginal_coverage_fraction']=counts[prefix+'_marginal_covered']/nt
        d[prefix+'_determinate_fraction']=counts[prefix+'_determinate']/k
    if meta['scope']=='overall':planned=7200 if meta['campaign']=='original36' else 6000
    elif meta['campaign']=='original36':planned=200
    elif meta['campaign']=='matched6':planned=200 if meta['scope']=='fixture' else 1000
    elif meta['campaign']=='calibration_source':planned=100 if meta['scope']=='fixture' else 500
    else:planned=20 if meta['scope']=='fixture' else 100
    d['observations_planned']=planned;d['observations_missing']=planned-n
    assert planned>=n
    for old in ['below','abstain','above']:
        for new in ['below','abstain','above']:d.setdefault(f'transition_{old}_to_{new}',0)
    d['width_tightening']=d['before_mean_width']-d['after_mean_width']
    d['width_tightening_percent']=100*d['width_tightening']/d['before_mean_width'] if d['before_mean_width'] else None
    net=counts['after_determinate']-counts['before_determinate'];d['net_extra_determinate']=net;d['extra_determinate_percentage_points']=100*net/k
    if counts['historical_elapsed_pairs']:
        d['mean_extra_elapsed_s']=counts['extra_elapsed_s']/counts['historical_elapsed_pairs']
        d['extra_elapsed_s_per_net_determination']=counts['extra_elapsed_s']/net if net>0 else None
    if counts['refinement_cpu_records']:
        d['mean_refinement_total_cpu_s']=counts['refinement_total_cpu_s']/counts['refinement_cpu_records']
        d['refinement_total_cpu_s_per_net_determination']=counts['refinement_total_cpu_s']/net if net>0 else None
    # Explicit zeros are necessary: readers must distinguish absence from missingness.
    for key in ['newly_determinate','newly_correct','newly_incorrect','lost_determinate','both_determinate_agree','opposite_decisions','both_abstain','before_incorrect','after_incorrect','before_empty','after_empty','before_fallback','after_fallback']:
        d.setdefault(key,0)
    return d

def csvwrite(path, rows):
    names=list(dict.fromkeys(k for row in rows for k in row))
    temp=path.with_suffix(path.suffix+'.tmp')
    with temp.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=names);w.writeheader();w.writerows(rows)
    os.replace(temp,path)

def summarize(args):
    input_sha256=sha(INPUT)
    groups={};counts=collections.Counter();validated=0
    def add(meta,v):
        key=json.dumps(meta,sort_keys=True)
        if key not in groups:groups[key]=[meta,collections.Counter()]
        groups[key][1].update(v)
    with gzip.open(INPUT,'rt') as f:
        for line in f:
            o=json.loads(line);campaign=o['campaign'];counts[campaign]+=1;ms={m['method']:m for m in o['methods']}
            for m in ms.values():check_method(o,m);validated+=1
            if campaign in ['original36','matched6']:
                comparisons=[('conservative','sharp')];target_groups=[('all',list(range(len(o['truth']))))]
                condition={k:o[k] for k in (['scenario','n','sigma','a_ratio','perturbation'] if campaign=='original36' else ['cell','n','sigma'])}
                if campaign=='matched6':condition['perturbation']=o['condition']['perturb']
            else:
                comparisons=[('no_calibration','source_split_budget'),('no_calibration','noisy_calibration'),('source_split_budget','noisy_calibration')] if campaign=='calibration_source' else [('rectangle','refinement'),('no_calibration','refinement'),('source_split_budget','refinement')]
                target_groups=[('all',list(range(len(o['truth'])))),('measured',[i for i,t in enumerate(o['targets']) if t==o['cal_target']]),('unmeasured',[i for i,t in enumerate(o['targets']) if t!=o['cal_target']])]
                condition={k:o[k] for k in ['sigma','factor','pattern']}
                if 'budget' in o:condition['budget']=o['budget']
            for before,after in comparisons:
                for target_group,indices in target_groups:
                    assert indices
                    z=pair(o,ms[before],ms[after],indices)
                    base=dict(campaign=campaign,before=before,after=after,target_group=target_group)
                    add(base|dict(scope='condition')|condition,z)
                    if 'fixture' in o:add(base|dict(scope='fixture',fixture=o['fixture'])|condition,z)
                    # Overall counts for the sharp against conservative comparison; the opportunities are not independent trials.
                    if campaign in ['original36','matched6']:add(base|dict(scope='overall'),z)
    rows=[finish(meta,v) for meta,v in groups.values()]
    sharp=[r for r in rows if r['campaign'] in ['original36','matched6']]
    source=[r for r in rows if r['campaign']=='calibration_source']
    refin=[r for r in rows if r['campaign'].startswith('calibration_') and r['campaign']!='calibration_source']
    csvwrite(OUT/'decision_value_sharp.csv',sharp);csvwrite(OUT/'decision_value_calibration_source.csv',source);csvwrite(OUT/'decision_value_refinement.csv',refin)
    summaries=[r for r in rows if r['scope']=='overall' or (r['scope']=='condition' and r['target_group']=='all')]
    result=dict(status='completed',new_predictions=False,new_random_draws=False,thresholds=THRESHOLDS,guard=GUARD,interpretation='Descriptive post hoc transitions on saved predictions, not new independent evidence. No binomial uncertainty or newly selected thresholds.',records=dict(counts),validated_method_summaries=validated,rows_by_file={'decision_value_sharp.csv':len(sharp),'decision_value_calibration_source.csv':len(source),'decision_value_refinement.csv':len(refin)},summary=summaries,input_sha256=input_sha256,limitations=['Historical method elapsed_s is wall time; isolated CPU cost for sharp versus conservative is unavailable.','Refinement CPU includes rectangle initialization and witnesses, so total CPU per extra decision is reported; pure incremental cost over rectangle cannot be recovered.','CPU/GPU refinement records and successive budgets reuse observations and are never pooled. CPU128 completion is partial.','Only observed synthetic truth assesses correctness; no biological decision accuracy is established.','Original36 has one saved fixture per scenario; matched6 has five fixture instances per cell with shared family noise streams.'])
    js(OUT/'decision_value.json',result)
    # The decision rule at the threshold boundary, and for empty and fallback reports.
    assert decision('interval',.5+2*GUARD,.8,.5)==1
    assert decision('interval',.5,.8,.5)==0
    assert decision('interval',.1,.5-2*GUARD,.5)==-1
    assert decision('interval',.1,.5-GUARD,.5)==0
    assert decision('empty',0,0,.5)==decision('fallback',.9,.99,.5)==0
    for r in sharp:
        if r['scope']=='overall':print(json.dumps(r,sort_keys=True))

def main():
    parser=argparse.ArgumentParser(description='Threshold decisions supported by the saved interval reports.')
    parser.add_argument('action',choices=['extract','summarize'])
    parser.add_argument('--repository',default=str(ROOT.parents[1]),help='repository root holding the raw outputs read by extract (default: this repository)')
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.action=='extract':extract(args)
    else:summarize(args)
if __name__=='__main__':main()
