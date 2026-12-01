#!/usr/bin/env python
"""JSON interface to the reporting rule.

    python3 bounds/panel/infer.py response bounds/panel/configs/inference_example.json [--output FILE]
    python3 bounds/panel/infer.py calibrated <input.json> [--output FILE]

The input file holds the keyword arguments of report_response or
report_calibrated (riscpool.identification_reporting). The report, with its
threshold decisions, is printed as JSON or written to --output.
"""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from riscpool import identification as I
from riscpool import identification_reporting as R

def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['response','calibrated']);p.add_argument('input',type=Path);p.add_argument('--output',type=Path);a=p.parse_args()
    payload=json.loads(a.input.read_text());fn=R.report_response if a.mode=='response' else R.report_calibrated
    result=fn(**payload);result['threshold_decisions']=R.threshold_decisions(result)
    text=json.dumps(I.json_safe(result),indent=2,allow_nan=False)+'\n'
    if a.output:a.output.write_text(text)
    else:print(text,end='')
if __name__=='__main__':main()
