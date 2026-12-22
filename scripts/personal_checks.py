"""Personal-reference evaluation on the repetitions that follow calibration, with its controls: camera view, time order,
message rates and component ablation. Repetition order: recording id, then repetition index.
Usage: python scripts/personal_checks.py <results dir> <REHAB24-6 Segmentation.csv> <out dir>"""
import sys, os, json
import numpy as np, pandas as pd
from scipy.stats import rankdata
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_personal_tables as T

KEY = T.KEY
SCORED = ['amplitude', 'end_range', 'shape', 'secondary', 'compensation', 'posture']
ALL8 = SCORED + ['tempo', 'smoothness']
REHAB = [s for s in T.SOURCES if s[0] != 'uiprmd']
THR = 0.7


def order_table(res, seg):
    """One row per annotated REHAB24-6 repetition: running index, calibration flag, view relative to calibration."""
    d = pd.read_csv(os.path.join(res, 'personal_rehab3d.csv'))
    a = pd.read_csv(seg, sep=None, engine='python').rename(columns={'video_id': 'tid'})
    names = {}
    for t, e in d.groupby('tid').exercise.first().items():
        names[a.loc[a.tid == t, 'exercise_id'].iloc[0]] = e
    subj = d.groupby('tid').subject.first()
    pid = {a.loc[a.tid == t, 'person_id'].iloc[0]: s for t, s in subj.items()}
    a['exercise'] = a.exercise_id.map(names); a['subject'] = a.person_id.map(pid)
    a['rep'] = a.groupby('tid').repetition_number.rank().astype(int) - 1
    a = a.sort_values(['exercise', 'subject', 'tid', 'rep'])
    a['ord'] = a.groupby(['exercise', 'subject']).cumcount()
    c = a[a.correctness == 1].groupby(['exercise', 'subject']).head(3)
    g = c.groupby(['exercise', 'subject'])
    info = pd.DataFrame(dict(last=g.ord.max(), cview=g.cam17_orientation.agg(lambda x: x.mode()[0]), ncal=g.size())).reset_index()
    a = a.merge(info[info.ncal == 3], on=['exercise', 'subject'], how='left')
    a['later'] = a.ord > a['last']; a['gap'] = a.ord - a['last']; a['same_view'] = a.cam17_orientation == a.cview
    return a[KEY + ['ord', 'later', 'gap', 'same_view', 'correctness', 'cam17_orientation']]


def load(res, src, order=None):
    df = pd.read_csv(os.path.join(res, f'personal_{src}.csv'))
    for tag, fn in (('st_loso', f'stgcn_{src}.csv'), ('st_pers', f'stgcn_personal_{src}.csv')):
        g = os.path.join(res, fn)
        if os.path.exists(g):
            s = pd.read_csv(g)
            if 'variant' in s:
                s = s[s.variant == ('pers' if tag == 'st_pers' else 'loso')]
            df = df.merge(s[KEY + ['b_stgcn']].rename(columns={'b_stgcn': tag}), on=KEY, how='left')
            assert df[tag].notna().all()
    if order is not None:
        n = len(df); df = df.merge(order, on=KEY, how='left'); assert len(df) == n and (df.correct == df.correctness).all()
        df = df[df.later.astype(bool)].copy(); df['index_only'] = -df.gap
    return df


def gm(d, pre, keys):
    return np.exp(np.log(np.clip(d[[f'{pre}_c_{k}' for k in keys]].values, 1e-3, 1)).mean(1))


def pairs(d, cols):
    rows = []
    for (ex, s), g in d.groupby(['exercise', 'subject']):
        c, i = g[g.correct == 1], g[g.correct == 0]
        for x in c.itertuples():
            for y in i.itertuples():
                rows.append([ex, s, x.ord > y.ord, x.same_view, y.same_view] +
                            [float(getattr(x, m) > getattr(y, m)) + .5 * float(getattr(x, m) == getattr(y, m)) for m in cols])
    return pd.DataFrame(rows, columns=['ex', 's', 'later', 'cv', 'iv'] + cols)


def main(res, seg, out):
    os.makedirs(out, exist_ok=True)
    O = order_table(res, seg); N = {}
    # block structure of the recordings
    sw = O.groupby('tid').correctness.apply(lambda y: int((y.values[1:] != y.values[:-1]).sum()))
    both = O.groupby('tid').correctness.nunique() == 2
    first = O.groupby('tid').correctness.first()
    N['blocks'] = dict(recordings=len(sw), both=int(both.sum()), switches=sw[both].value_counts().sort_index().to_dict(),
                       starts_correct=int((first[both] == 1).sum()))
    tabs, view, fb, abl, ordr, perex = [], [], [], [], [], {}
    for src, lab in T.SOURCES:
        d = load(res, src, None if src == 'uiprmd' else O)
        cols = [c for c, _ in T.METHODS if c in d]
        t = T.boot_table(d, cols, T.REF); t.insert(0, 'source', lab); tabs.append(t)
        N[f'n_{src}'] = dict(n=len(d), correct=int(d.correct.sum()), subjects=int(d.subject.nunique()))
        perex[lab] = {c: {e: round(T._auc(g.correct.values, g[c].values), 3) for e, g in d.groupby('exercise')} for c in ['pmix_dks', 'loso_dks', 'pers_b_angle_dtw']}
        # messages
        w = d[[f'pmix_c_{k}' for k in ALL8]]; m8 = w.min(axis=1) <= THR; m6 = d[[f'pmix_c_{k}' for k in SCORED]].min(axis=1) <= THR
        lo8 = d[[f'loso_c_{k}' for k in ALL8]].min(axis=1) <= THR
        r = dict(source=lab)
        for tag, m in (('pers8', m8), ('pers6', m6), ('pop8', lo8)):
            r[tag + '_correct'] = float(m[d.correct == 1].mean()); r[tag + '_incorrect'] = float(m[d.correct == 0].mean())
        if src != 'uiprmd':
            for v in (True, False):
                r[f'pers8_correct_{"same" if v else "other"}'] = float(m8[(d.correct == 1) & (d.same_view == v)].mean())
                r[f'pers8_incorrect_{"same" if v else "other"}'] = float(m8[(d.correct == 0) & (d.same_view == v)].mean())
        r['weakest_in_flagged_correct'] = w[m8 & (d.correct == 1)].idxmin(axis=1).str[7:].value_counts(normalize=True).round(3).to_dict()
        fb.append(r)
        # ablation with the personal reference
        V = {'full': gm(d, 'pmix', SCORED), 'tempo+smooth': gm(d, 'pmix', ALL8), 'scales from personal': d.pers_dks.values,
             'arithmetic mean': d[[f'pmix_c_{k}' for k in SCORED]].mean(1).values, 'minimum': d[[f'pmix_c_{k}' for k in SCORED]].min(axis=1).values}
        assert np.allclose(V['full'], d.pmix_dks, atol=1e-6), lab
        for k in SCORED:
            V['no ' + k] = gm(d, 'pmix', [x for x in SCORED if x != k])
        for k, v in V.items():
            abl.append(dict(source=lab, variant=k, auc=T.macro(d.assign(v=v), 'v')))
        if src != 'uiprmd':
            for nm, z in (('all', d), ('same', d[d.same_view]), ('other', d[~d.same_view])):
                tt = T.boot_table(z, cols + ['index_only'], T.REF); tt.insert(0, 'subset', nm); tt.insert(0, 'source', lab)
                tt['n'] = len(z); tt['n_correct'] = int(z.correct.sum()); view.append(tt)
            P = pairs(d, ['pmix_dks', 'loso_dks', 'pers_b_angle_dtw', 'st_loso'])
            rng = np.random.default_rng(0)
            for nm, z in (('correct first', P[~P.later]), ('correct later', P[P.later]), ('incorrect calib view, correct other view', P[~P.cv.astype(bool) & P.iv.astype(bool)])):
                c = z.groupby(['ex', 's'])[['pmix_dks', 'loso_dks', 'pers_b_angle_dtw', 'st_loso']].mean()
                S = c.index.get_level_values(1); u = S.unique(); by = {s: c[S == s] for s in u}; B = []
                for _ in range(2000):
                    q = pd.concat([by[s] for s in rng.choice(u, len(u))]); B.append(q.pmix_dks.mean() - q.loso_dks.mean())
                ordr.append(dict(source=lab, pairs=nm, n=len(z), cells=len(c), **c.mean().to_dict(), dlo=np.percentile(B, 2.5), dhi=np.percentile(B, 97.5)))
        print(lab, 'done', flush=True)
    tab = pd.concat(tabs); tab.to_csv(f'{out}/table_personal.csv', index=False)
    pd.concat(view).to_csv(f'{out}/table_view.csv', index=False); pd.DataFrame(fb).to_csv(f'{out}/table_messages.csv', index=False)
    A = pd.DataFrame(abl).pivot(index='variant', columns='source', values='auc')[[l for _, l in T.SOURCES]]; A.to_csv(f'{out}/table_ablation_personal.csv')
    pd.DataFrame(ordr).to_csv(f'{out}/table_order.csv', index=False)
    # learning curve on the same test repetitions
    keep = O[O.later.astype(bool)][KEY]; rd = pd.read_csv
    cur = {}
    try:
        pd.read_csv = lambda f, *a, **k: rd(f, *a, **k).merge(keep, on=KEY) if '_curve_' in str(f) else rd(f, *a, **k)
        for src in ('rehab3d', 'rehab_mp17'):
            c, per = T.curve(res, src); c['p_personal_holm'] = T.holm(c.p_personal.values); cur[src] = c
            c.to_csv(f'{out}/table_curve_{src}.csv', index=False)
    finally:
        pd.read_csv = rd
    N['per_exercise'] = perex; json.dump(N, open(f'{out}/numbers.json', 'w'), indent=1)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 300)
    print(json.dumps(N)); print(tab.round(3).to_string()); print(pd.concat(view).round(3).to_string()); print(pd.DataFrame(fb).round(3).T.to_string())
    print(A.round(3).to_string()); print(pd.DataFrame(ordr).round(3).to_string())
    for k, c in cur.items(): print(k); print(c.round(3).to_string())


if __name__ == '__main__':
    main(*sys.argv[1:4])
