"""Shared paths, imports and JSON helpers of the benchmark scripts.

`I` and `R` are the library modules src/riscpool/identification.py and
identification_reporting.py; `refinement` is
bounds/refinement/code/refinement.py.
"""
from pathlib import Path
import json,os,sys,importlib.util
ROOT=Path(__file__).resolve().parents[1]
sys.dont_write_bytecode=True
sys.path.insert(0,str(ROOT.parents[1]/'src'))
from riscpool import identification as I
from riscpool import identification_reporting as R
spec=importlib.util.spec_from_file_location('refinement',ROOT.parent/'refinement/code/refinement.py')
refinement=importlib.util.module_from_spec(spec);spec.loader.exec_module(refinement)
def atomic(path,obj):
 path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(I.json_safe(obj),indent=2,allow_nan=False)+'\n');os.replace(tmp,path)
def read(path):return json.loads(Path(path).read_text())
