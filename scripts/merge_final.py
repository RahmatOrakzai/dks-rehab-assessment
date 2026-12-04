"""Build the result tables used by the paper: the E2/E4 baseline runs (exp_main.py) joined with the final
DKS scores (exp_v2.py). Afterwards `dks`, `dks_cal`, `c_*` and the ablation columns refer to the final
method; the seven-scalar-component variant is kept as `dks7`.
Usage: python merge_final.py <baseline dir> <final-DKS dir> <out dir>"""
import sys, os, glob, shutil
import numpy as np, pandas as pd
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import method as M, evalkit as E

BASE, FIN, OUT = sys.argv[1:4]
os.makedirs(OUT, exist_ok=True)
KEY = ['exercise', 'subject', 'tid', 'rep', 's', 'e']   # KIMORE has a few duplicated trial ids
SCORED = ['amplitude', 'end_range', 'shape', 'secondary', 'compensation', 'posture']
ALL8 = ['amplitude', 'end_range', 'shape', 'tempo', 'smoothness', 'secondary', 'compensation', 'posture']
u = np.vectorize(M.to_unit)


def comps(d, ref):
    C = {k: u(d[f'{ref}_{k}'].fillna(0).values) for k in M.COMPONENTS}
    C['secondary_peak'] = C['secondary']
    C['secondary'] = np.minimum(C['secondary'], u(d[f'{ref}_secondary_curve'].fillna(0).values))
    C['posture'] = u(d[f'{ref}_posture_mean'].fillna(0).values)
    return C


def geo(C, keys):
    return np.exp(np.log(np.clip(np.stack([C[k] for k in keys], 1), 1e-3, 1)).mean(1))


def calibrated(d, Z):
    out = np.full(len(d), np.nan)
    kim = d.dataset.iloc[0] == 'KIMORE'
    for ex in d.exercise.unique():
        for s in d.subject[d.exercise == ex].unique():
            tr = ((d.exercise == ex) & (d.subject != s)).values
            te = ((d.exercise == ex) & (d.subject == s)).values
            if kim:
                y = d.clin.values[tr]
                ok = np.isfinite(y)
                if ok.sum() > 10:
                    out[te] = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(Z[tr][ok], y[ok]).predict(Z[te])
            else:
                y = d.correct.values[tr]
                if len(np.unique(y)) == 2:
                    w = E.fit_nonneg_logistic(Z[tr], y)
                    out[te] = 1 / (1 + np.exp(-(w[0] + Z[te] @ w[1:])))
    return out


def final_columns(d2, with_ablation=True):
    C = comps(d2, 'g')
    o = pd.DataFrame({k: d2[k] for k in KEY})
    o['dks'] = geo(C, SCORED)
    o['dks_cal'] = calibrated(d2, np.stack([-np.log(np.clip(C[k], 1e-3, 1)) for k in ALL8], 1))
    o['feedback_joint'] = d2['g_posture_joint']
    for k in ALL8:
        o[f'c_{k}'] = C[k]
    if with_ablation:
        o['dks7'] = geo({**C, 'secondary': C['secondary_peak']}, M.COMPONENTS)
        o['dks_mean'] = np.mean(np.stack([C[k] for k in SCORED], 1), 1)
        o['dks_min'] = np.min(np.stack([C[k] for k in SCORED], 1), 1)
        o['dks_dba'] = geo(comps(d2, 'dba'), SCORED)
        o['dks_oneref'] = geo(comps(d2, 'one'), SCORED)
        o['abl_with_ts'] = geo(C, ALL8)
        o['abl_sec_peak'] = geo({**C, 'secondary': C['secondary_peak']}, SCORED)
        for k in SCORED:
            o[f'abl_no_{k}'] = geo(C, [x for x in SCORED if x != k])
    return o


DROP = ['dks', 'dks_cal', 'dks_dba', 'dks_oneref', 'dks_mean', 'dks_min', 'feedback'] + \
       [f'c_{k}' for k in M.COMPONENTS] + [f'd_{k}' for k in M.COMPONENTS] + [f'abl_no_{k}' for k in M.COMPONENTS] + ['abl_shape_only']
for name in ['uiprmd', 'rehab3d', 'rehab_c17', 'rehab_c18', 'rehab_mp17', 'rehab_mp18', 'kimore']:
    if not all(os.path.exists(os.path.join(dd, f'{p}_{name}.csv')) for dd, p in ((BASE, 'e2'), (FIN, 'v2'))):
        print('skip', name, '(no base/final input)'); continue      # merge only the datasets that were (re)run
    d1, d2 = pd.read_csv(os.path.join(BASE, f'e2_{name}.csv')), pd.read_csv(os.path.join(FIN, f'v2_{name}.csv'))
    m = d1.drop(columns=[c for c in DROP if c in d1]).merge(final_columns(d2), on=KEY, how='left', validate='one_to_one')
    assert m.dks.notna().all(), name
    m.to_csv(os.path.join(OUT, f'e2_{name}.csv'), index=False)
    print(name, len(m))
for f in sorted(glob.glob(os.path.join(FIN, 'v2n_*.csv'))):
    tag = os.path.basename(f)[4:]
    d1 = pd.read_csv(os.path.join(BASE, f'e4n_{tag}'))
    m = d1.drop(columns=[c for c in DROP if c in d1]).merge(final_columns(pd.read_csv(f), False), on=KEY, how='left',
                                                             validate='one_to_one')
    m.to_csv(os.path.join(OUT, f'e4n_{tag}'), index=False)
    print('noise', tag, len(m), int(m.dks.isna().sum()))
