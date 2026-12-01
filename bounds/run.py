#!/usr/bin/env python3
"""Command-line entry of the 36-scenario simulation study.

    python3 bounds/run.py check [--config bounds/configs/smoke.json]
    python3 bounds/run.py simulate|calibration|baselines|sensitivity|runtime --config bounds/configs/<name>.json
    python3 bounds/run.py summarize
    python3 bounds/run.py figures --results bounds/results
    python3 bounds/run.py infer --input <file.json>

Exit status: 0 success, 2 invalid input, 3 infeasible region, 4 failure, 5 wall-time cap reached.
"""
import argparse,io,json,os,sys,time,traceback,unittest
from pathlib import Path
for key in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
ROOT=Path(__file__).resolve().parent;REPO=ROOT.parent
sys.path.insert(0,str(REPO/'src'));sys.path.insert(0,str(ROOT))
from riscpool import identification as I

def check(config):
    sys.path.insert(0,str(ROOT/'tests'));import test_identification as tests
    buf=io.StringIO();suite=unittest.defaultTestLoader.loadTestsFromModule(tests);t=time.perf_counter();result=unittest.TextTestRunner(stream=buf,verbosity=2).run(suite)
    out={'name':'scientific_checks','status':'OK' if result.wasSuccessful() else 'FAILED','tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'stdout':buf.getvalue(),'elapsed_s':time.perf_counter()-t,'counterexamples':tests.COUNTEREXAMPLES,'precision':'float64; selected 70-decimal reference','tolerances':{'scaled_residual':1e-10,'occupancy_absolute':1e-8}}
    (ROOT/'verification_report.json').write_text(json.dumps(out,indent=2));(ROOT/'counterexamples.json').write_text(json.dumps(tests.COUNTEREXAMPLES,indent=2));print(buf.getvalue())
    if not result.wasSuccessful():return 4
    if config:
        import experiments
        c=json.loads(Path(config).read_text());res=experiments.simulate(c,config)
        return 0 if res['status']=='OK' else 4
    return 0

def infer(path):
    c=json.loads(Path(path).read_text())
    for key in ['identity','target_ids','observation_type','units','x','xp','background_assumptions','provenance']:
        if key not in c:raise I.InvalidInput('missing schema field '+key)
    if c['units'] not in ['molecules_per_cell','molar','consistent_arbitrary_mass']:
        raise I.InvalidInput('unsupported or unstated common mass units')
    if len(c['target_ids'])!=len(c['x']):raise I.InvalidInput('target identity count mismatch')
    if c['observation_type']=='exact_calibrated_fraction':
        out=I.identified_set_exact(c['q'],c['x'],c['xp'],c.get('a_bounds'))
    elif c['observation_type']=='simultaneous_calibrated_fraction_box':
        out=I.response_bounds_box(c['q_lower'],c['q_upper'],c['x'],c['xp'],c['a_bounds'],c.get('delta_bounds',[0,0]),c.get('targets'))
    elif c['observation_type']=='exact_source_interval_calibration':
        out=I.calibrate_interval(c['q'],c['x'],c['xcal'],c['target_index'],c['qcal_interval'])
    else:raise I.InvalidInput('unrecognized observation model; no expression-to-occupancy conversion')
    print(json.dumps(I.json_safe({'input':c,'result':out}),indent=2,allow_nan=False));return 0

def main():
    ap=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);sp=ap.add_subparsers(dest='command',required=True)
    for name in ['check','simulate','calibration','baselines','sensitivity','runtime']:
        p=sp.add_parser(name);p.add_argument('--config',required=name!='check')
    p=sp.add_parser('infer');p.add_argument('--input',required=True)
    p=sp.add_parser('figures');p.add_argument('--results',required=True)
    sp.add_parser('summarize')
    args=ap.parse_args();code=0;error=None
    try:
        if args.command=='check':code=check(args.config)
        elif args.command in ['simulate','calibration','baselines','sensitivity','runtime']:
            import experiments
            c=json.loads(Path(args.config).read_text());out=getattr(experiments,args.command)(c,args.config);code=0 if out['status']=='OK' else 4
        elif args.command=='infer':code=infer(args.input)
        elif args.command=='summarize':
            import reporting;reporting.summarize()
        elif args.command=='figures':
            import reporting;reporting.figures(Path(args.results))
    except I.InvalidInput:code=2;error=traceback.format_exc()
    except I.InfeasibleRegion:code=3;error=traceback.format_exc()
    except TimeoutError:code=5;error=traceback.format_exc()
    except Exception:code=4;error=traceback.format_exc()
    if error:print(error,file=sys.stderr)
    return code
if __name__=='__main__':raise SystemExit(main())
