"""Draw the numerical-checks figure from saved data.

Usage, from the repository root:

    python3 bounds/benchmark/experiments/redraw_witnesses.py

Reads adversarial_verification.json (60 bound endpoints with the response of
the physical witness solved directly at each) and B_paired_by_fixture.csv (the
largest endpoint gap of a generic optimizer on the same box, per system and
cell) and writes bounds/benchmark/figures/numerical_checks_extended.{pdf,svg,png}.
Nothing is recomputed.
"""
from pathlib import Path
import json,csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
R=Path(__file__).resolve().parent;OUT=R.parent/'figures';OUT.mkdir(exist_ok=True)
w=json.loads((R/'adversarial_verification.json').read_text())['witnesses'];assert len(w)==60
rows=list(csv.DictReader((R/'B_paired_by_fixture.csv').open()));g=[r for r in rows if r['method']=='generic_box'];assert len(g)==15
plt.rcParams.update({'font.size':8,'axes.titlesize':8,'axes.labelsize':8,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none'})
fig,axs=plt.subplots(1,3,figsize=(7.2,2.2),layout='constrained')
axs[0].plot([0,1],[0,1],color='#a0a0a0',lw=1)
axs[0].scatter([z['claimed'] for z in w],[z['independent'] for z in w],color='#227d91',s=10,alpha=.7,edgecolors='none')
axs[0].set(xlabel='Calculated bound',ylabel='Physical witness response',title='a  Bound and witness agreement')
axs[1].semilogy([z['absolute_error']+1e-17 for z in w],'.',color='#227d91')
axs[1].set(xlabel='Witness index',ylabel='Absolute response error',title='b  All 60 witness errors')
axs[2].semilogy([float(z['max_generic_error'])+1e-17 for z in g],'.',color='#227d91')
axs[2].set(xlabel='System and cell',ylabel='Largest same-box endpoint gap',title='c  Generic optimization gaps')
for ax in axs:ax.tick_params(labelsize=7)
for ext in ['pdf','svg','png']:fig.savefig(OUT/f'numerical_checks_extended.{ext}',dpi=400,bbox_inches='tight',pad_inches=.04)
plt.close(fig)
print('Drew 60 agreement points, 60 error points and 15 generic gaps.')
