"""Score DKS v2 variants from the deviation tables written by exp_v2.py.
Usage: python eval_v2.py <v2 csv> [variant ...]   (no variants: print the development grid)"""
import sys, os
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import method as M, evalkit as E

CORE = ['amplitude', 'end_range', 'shape', 'secondary', 'compensation']
AGG = {
    'geo7': M.COMPONENTS,
    'geo5': CORE,
    'geo5+seccurve': ['amplitude', 'end_range', 'shape', 'secondary*', 'compensation'],
    'geo5+posture': CORE + ['posture'],
    'geo5+seccurve+posture': ['amplitude', 'end_range', 'shape', 'secondary*', 'compensation', 'posture'],
    'geo7+seccurve+posture': ['amplitude', 'end_range', 'shape', 'tempo', 'smoothness', 'secondary*',
                              'compensation', 'posture'],
}
REFS = ['g', 'l20', 'l40']

# FROZEN v2 (selected on UI-PRMD only, before any held-out run): global reference; geometric mean of
# amplitude, end range, shape, secondary* (worse of peak/trough and whole-curve), compensation and
# posture (mean deviation over all unconfigured angles). Tempo and smoothness are reported, not aggregated.
FROZEN = ['amplitude', 'end_range', 'shape', 'secondary*', 'compensation', 'posture_mean']
AGG['v2'] = FROZEN
# exploratory, after the held-out runs: posture restricted to the exercise's body half
for _n in ('half', 'halfonly', 'other'):
    AGG['v2_' + _n] = FROZEN[:-1] + ['posture_' + _n]
CAL_KEYS = FROZEN + ['tempo', 'smoothness']


def components(df, ref):
    u = np.vectorize(M.to_unit)
    C = {k: u(df[f'{ref}_{k}'].fillna(0).values) for k in M.COMPONENTS + ['posture', 'posture_top3', 'posture_mean', 'posture_half', 'posture_halfonly', 'posture_other', 'secondary_curve'] if f'{ref}_{k}' in df}
    C['secondary*'] = np.minimum(C['secondary'], C['secondary_curve'])
    return C


def score(df, ref, agg):
    C = components(df, ref)
    V = np.clip(np.stack([C[k] for k in AGG[agg]], 1), 1e-3, 1)
    return np.exp(np.log(V).mean(1))


def add_variants(df, names=None):
    names = names or [f'{r}:{a}' for r in REFS for a in AGG]
    for n in names:
        r, a = n.split(':')
        if f'{r}_amplitude' in df:
            df[n] = score(df, r, a)
    return [n for n in names if n in df]


if __name__ == '__main__':
    df = pd.read_csv(sys.argv[1])
    names = add_variants(df, sys.argv[2:] or None)
    lab = 'clin' if df.dataset.iloc[0] == 'KIMORE' else 'correct'
    res = {}
    for n in names:
        if lab == 'correct':
            res[n] = E.macro_auc(df, n)
        else:
            from scipy.stats import spearmanr
            g = df.groupby(['exercise', 'tid']).agg(**{n: (n, 'mean'), 'clin': ('clin', 'first')}).reset_index()
            res[n] = np.mean([spearmanr(x[n], x.clin, nan_policy='omit')[0] for _, x in g.groupby('exercise')])
    print(pd.Series(res).sort_values(ascending=False).round(3).to_string())
