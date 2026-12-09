#!/usr/bin/env python3
"""Generate compact, typed paper tables and figures from result JSON."""
import argparse, json, math
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

METRICS=('atomic_r2','familiar_r2','heldout_r2','depth3_r2','mean_iia')
LABELS={'atomic_r2':'Atomic','familiar_r2':'Familiar','heldout_r2':'Held-out','depth3_r2':'Depth-3','mean_iia':'IIA'}
def latex(s):
    return ''.join({'\\':r'\textbackslash{}','&':r'\&','%':r'\%','$':r'\$','#':r'\#','_':r'\_','{':r'\{','}':r'\}','~':r'\textasciitilde{}','^':r'\textasciicircum{}'}.get(c,c) for c in str(s))
def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--results-dir',type=Path,default=Path('results')); ap.add_argument('--output-dir',type=Path,default=Path('paper/generated')); a=ap.parse_args(); a.output_dir.mkdir(parents=True,exist_ok=True)
    records=[]
    all_json=[]
    for f in sorted(a.results_dir.rglob('*.json')):
        try:
            d=json.loads(f.read_text())
            if isinstance(d,dict):
                all_json.append((f,d))
                if isinstance(d.get('seed'),int): records.append(d)
        except (ValueError,OSError): pass
    groups={}
    for r in records: groups.setdefault((r.get('experiment_id','unknown'),r.get('arm',r.get('architecture',r.get('variant','default')))),[]).append(r)
    lines=['% Typed summary from available per-seed records.']
    for (exp,arm),rs in sorted(groups.items()):
        lines += [r'\subsection*{'+latex(exp)+' / '+latex(arm)+'}',r'\begin{tabular}{lrrrrr}',r' & Atomic & Familiar & Held-out & Depth-3 & IIA \\ \hline']
        vals=[]
        for m in METRICS:
            xs=[r[m] for r in rs if isinstance(r.get(m),(int,float))]
            mean=sum(xs)/len(xs) if xs else None
            sd=math.sqrt(sum((x-mean)**2 for x in xs)/(len(xs)-1)) if len(xs)>1 else None
            vals.append((m,mean,sd))
        lines.append(' & '.join('--' if x is None else (f'{x:.3f} $\\pm$ {s:.3f}' if s is not None else f'{x:.3f} (n=1)') for _,x,s in vals)+' \\\\')
        lines.append(r'\end{tabular}')
    (a.output_dir/'results.tex').write_text('\n'.join(lines)+'\n')
    app=[r'\section*{Per-seed appendix}',r'\begin{longtable}{lr rrrrr}',r'Experiment & Seed & Atomic & Familiar & Held-out & Depth-3 & IIA \\ \hline']
    for r in records:
        cells=[latex(r.get('experiment_id','')),str(r['seed'])]+[f"{r[m]:.4f}" if isinstance(r.get(m),(int,float)) else '--' for m in METRICS]
        app.append(' & '.join(cells)+r' \\')
    app.append(r'\end{longtable}')
    (a.output_dir/'appendix.tex').write_text('\n'.join(app)+'\n')
    # Scientific figure includes only split R², excluding runtime/hardware metadata.
    if records:
        fig,ax=plt.subplots(figsize=(7,4)); names=[LABELS[m] for m in METRICS[:4]]
        for r in sorted(records,key=lambda z:z['seed']): ax.plot(names,[r.get(m,float('nan')) for m in METRICS[:4]],marker='o',alpha=.45,label=f"seed {r['seed']}")
        ax.set_ylabel('R²'); ax.set_title('Phase 1 split performance by seed'); ax.grid(axis='y',alpha=.25); fig.tight_layout(); fig.savefig(a.output_dir/'phase1_r2.png',dpi=180); plt.close(fig)
    iia=[]; matching=[]
    def walk(obj):
        if isinstance(obj,dict):
            for k,v in obj.items():
                if 'iia' in k.lower() and isinstance(v,list) and v and all(isinstance(row,list) for row in v): iia.append((k,v))
                if any(q in k.lower() for q in ('matching','baseline')) and isinstance(v,(dict,list)): matching.append((k,v))
                walk(v)
        elif isinstance(obj,list):
            for x in obj: walk(x)
    for _,d in all_json: walk(d)
    ii='\\n'.join('IIA matrix ('+latex(k)+'): '+latex(json.dumps(v)) for k,v in iia) if iia else 'IIA matrix: unavailable; no IIA matrix records are present.'
    mt='\\n'.join(latex(k)+': '+latex(json.dumps(v)) for k,v in matching) if matching else 'Baseline matching table: unavailable; no matched baseline records are present.'
    (a.output_dir/'iia.tex').write_text(ii+'\n')
    (a.output_dir/'matching.tex').write_text(mt+'\n')
    (a.output_dir/'inventory.tex').write_text(f"Available per-seed records: {len(records)}. Experiments without records, IIA matrices, and matched baselines are unavailable.\n")
if __name__=='__main__': main()
