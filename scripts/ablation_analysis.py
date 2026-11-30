#!/usr/bin/env python3
"""Post-hoc ablations reported in the paper (Sec. Ablations), from the 72 runs (no training).

Usage (from mgn_sensitivity/):  python scripts/ablation_analysis.py
"""
import csv, json, statistics as st
from collections import defaultdict
import numpy as np
from scipy import stats
R='results/connectivity'
rows=list(csv.DictReader(open('results/summary_table.csv')))
D=defaultdict(dict)  # D[ds][cond][seed]=row
for r in rows:
    c='mesh' if r['connectivity']=='mesh' else int(r['k'])
    r['hist']=json.load(open(f"{r.get('results_root') or R}/{r['run_name']}/seed{r['seed']}/history.json"))
    l=r['hist']['train_loss']; r['stalled']=l[-1]>0.5*l[0]
    D[r['dataset']].setdefault(c,{})[int(r['seed'])]=r
DS=['airfoil','cylinder_flow','deforming_plate','flag_simple']; KS=[3,6,9,12,16]; C=KS+['mesh']
rel=lambda r: float(r['mean_rel_l2']); mem=lambda r: float(r['peak_memory_mb'])
print("=== A: matched degree (mesh vs nearest-degree kNN)")
for ds in DS:
    deg=float(next(iter(D[ds]['mesh'].values()))['avg_degree'])
    k=min(KS,key=lambda k:abs(k-deg))
    a=[rel(D[ds][k][s]) for s in range(3)]; b=[rel(D[ds]['mesh'][s]) for s in range(3)]
    t,p=stats.ttest_rel(a,b)
    print(ds, f"deg={deg:.2f} k={k} knn={np.mean(a):.3f}±{np.std(a):.3f} mesh={np.mean(b):.3f}±{np.std(b):.3f} p={p:.3f} mem knn={np.mean([mem(D[ds][k][s]) for s in range(3)]):.0f} mesh={np.mean([mem(D[ds]['mesh'][s]) for s in range(3)]):.0f} edges knn={D[ds][k][0]['num_edges']} mesh={D[ds]['mesh'][0]['num_edges']}")
print("=== B: airfoil excluding non-training runs")
for c in C:
    v=[rel(r) for r in D['airfoil'][c].values() if not r['stalled']]; a=[rel(r) for r in D['airfoil'][c].values()]
    print(c, f"all={np.mean(a):.3f} n=3 | trained={np.mean(v):.3f}±{np.std(v):.3f} n={len(v)}")
print("=== C: one-way ANOVA over 6 conditions; eta^2")
for ds in DS:
    for excl in [False,True]:
        g=[[rel(r) for r in D[ds][c].values() if not (excl and r['stalled'])] for c in C]
        allv=np.concatenate(g); gm=allv.mean()
        ssb=sum(len(x)*(np.mean(x)-gm)**2 for x in g); sst=((allv-gm)**2).sum()
        F,p=stats.f_oneway(*[x for x in g if len(x)>0]) 
        print(ds, "excl" if excl else "all ", f"F={F:.2f} p={p:.4f} eta2={ssb/sst:.2f} n={len(allv)}")
        if ds!='airfoil': break
print("=== D: training budget: val rel l2, mean of evals in window ending at step S (5 evals = 50k)")
def valat(r,S,w=5):
    vs=r['hist']['val_step']; v=r['hist']['val_rel_l2']; i=vs.index(S); return float(np.mean(v[i-w+1:i+1]))
for ds in DS:
    out=[]
    means={S:{c:np.mean([valat(r,S) for r in D[ds][c].values()]) for c in C} for S in [250000,500000,1000000]}
    fin={c:np.mean([rel(r) for r in D[ds][c].values()]) for c in C}
    for S in [250000,500000,1000000]:
        rho=stats.spearmanr([means[S][c] for c in C],[fin[c] for c in C])[0]
        best=min(C,key=lambda c:means[S][c]); bestk=min(KS,key=lambda c:means[S][c])
        out.append(f"{S//1000}k: best={best} bestk={bestk} rho_vs_final={rho:.2f}")
    print(ds, " | ".join(out), "| final best", min(C,key=lambda c:fin[c]), "bestk", min(KS,key=lambda c:fin[c]))
    print("   val@1M vs final  rho=%.2f"%stats.spearmanr([means[1000000][c] for c in C],[fin[c] for c in C])[0], {c:round(means[1000000][c],3) for c in C})
print("=== E: checkpoint selection: best val (min over evals) vs final val; per-dataset ranking")
for ds in DS:
    mn={c:np.mean([min(r['hist']['val_rel_l2']) for r in D[ds][c].values()]) for c in C}
    fin={c:np.mean([rel(r) for r in D[ds][c].values()]) for c in C}
    rho=stats.spearmanr([mn[c] for c in C],[fin[c] for c in C])[0]
    print(ds, f"bestckpt best={min(C,key=lambda c:mn[c])} bestk={min(KS,key=lambda c:mn[c])} rho={rho:.2f}", {c:round(mn[c],3) for c in C})
