"""ST-GCN on all repetitions of one source for the population-reference table: macro AUC, 95% subject-cluster
bootstrap CI and the paired bootstrap test against DKS (population reference), Holm-bounded for the seven
comparisons of the table (p_holm <= 7 p_raw). Usage: python stgcn_population_cell.py <e2_results.csv> <stgcn.csv> <out.json>"""
import sys, json
import numpy as np, pandas as pd
import make_personal_tables as T
e2, st, out = sys.argv[1:4]
k = ['exercise', 'subject', 'tid', 'rep']
df = pd.read_csv(e2).merge(pd.read_csv(st)[k + ['b_stgcn']], on=k)
t = T.boot_table(df.rename(columns={'dks': 'dks_pop'}), ['dks_pop', 'b_stgcn'], 'dks_pop')
r = t[t.method == 'b_stgcn'].iloc[0]
res = dict(n=len(df), auc=float(r.auc), lo=float(r.lo), hi=float(r.hi), p_raw=float(r.p_raw),
           p_holm=float(min(1.0, 7 * r.p_raw)), dks_auc=float(t[t.method == 'dks_pop'].auc.iloc[0]))
json.dump(res, open(out, 'w'), indent=1); print(res)
