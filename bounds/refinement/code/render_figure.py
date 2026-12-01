"""Redraw figures/refinement.{pdf,svg,png} from results/summary/budget_matched.csv.

Usage, from the repository root:

    python3 bounds/refinement/code/render_figure.py
"""
import csv
from pathlib import Path
from analyze import plot
R=Path(__file__).resolve().parents[1]
rows=[]
for r in csv.DictReader((R/'results/summary/budget_matched.csv').open()):
 d={k:float(v) if v else None for k,v in r.items()};d['budget']=int(d['budget']);d['n']=int(d['n']);rows.append(d)
plot(rows)
