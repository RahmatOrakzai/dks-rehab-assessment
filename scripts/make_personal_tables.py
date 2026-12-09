"""Tables, figure and numbers for the personal-reference results.
Inputs (in <res>): personal_<src>.csv (exp_personal.py), stgcn_<src>.csv (exp_stgcn.py, other subjects),
stgcn_personal_<src>.csv (exp_stgcn_ext.py personal), dks_curve_rehab3d.csv and stgcn_curve_rehab3d.csv
(exp_dks_curve.py, exp_stgcn_ext.py curve), latency_personal_<src>.json (exp_latency_personal.py).
Outputs (in <out>): table_personal.csv, table_curve.csv, fig_label_efficiency.pdf, personal_numbers.json.
Usage: python make_personal_tables.py <res> <out>"""
import sys, os, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

B, SEED = 2000, 0
KEY = ['exercise', 'subject', 'tid', 'rep']
SOURCES = [('uiprmd', 'UI-PRMD'), ('rehab3d', 'R24 3D'), ('rehab_c17', 'c17-proj'), ('rehab_c18', 'c18-proj'),
           ('rehab_mp17', 'MP-c17'), ('rehab_mp18', 'MP-c18')]
METHODS = [('pmix_dks', 'DKS, personal reference'), ('loso_dks', 'DKS, population reference'),
           ('pers_b_angle_dtw', 'Angle DTW'), ('pers_b_guo_fused', 'Keypoint+angle DTW'),
           ('pers_b_kp_dtw', 'Keypoint DTW'), ('pers_b_ncc_kp', 'Keypoint NCC (previous system)'),
           ('st_loso', 'ST-GCN, other subjects'), ('st_pers', 'ST-GCN, other subjects + personal')]
REF = 'pmix_dks'


def _auc(y, x):
    """ROC AUC by the Mann-Whitney statistic (ties averaged); NaN if one class is missing."""
    from scipy.stats import rankdata
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return np.nan
    r = rankdata(x)
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def macro(df, c):
    a = [_auc(g.correct.values.astype(int), g[c].values) for _, g in df.groupby('exercise')]
    a = [v for v in a if np.isfinite(v)]
    if not a:
        raise ValueError('no exercise with both classes')
    return float(np.mean(a))


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); k = len(p); adj = np.empty(k); run = 0.0
    for i, j in enumerate(o):
        run = max(run, min(1.0, (k - i) * p[j])); adj[j] = run
    return adj


def _split(df, cols):
    """{exercise: {subject: (y, X)}} for fast resampling."""
    out = {}
    for ex, g in df.groupby('exercise'):
        out[ex] = {s: (h.correct.values.astype(int), h[cols].values.astype(float)) for s, h in g.groupby('subject')}
    return out


def _macro_draw(parts, ss, ncol):
    vals = []
    for ex, d in parts.items():
        ys, Xs = [], []
        for s in ss:
            if s in d:
                ys.append(d[s][0]); Xs.append(d[s][1])
        if not ys:
            continue
        y, X = np.concatenate(ys), np.concatenate(Xs)
        vals.append([_auc(y, X[:, j]) for j in range(ncol)])
    v = np.array(vals, float)
    ok = np.isfinite(v[:, 0])
    return v[ok].mean(0) if ok.any() else np.full(ncol, np.nan)


def boot_table(df, cols, ref):
    rng = np.random.default_rng(SEED)
    subs = np.array(sorted(df.subject.unique()))
    parts = _split(df, cols)
    point = {c: macro(df, c) for c in cols}
    D = np.array([_macro_draw(parts, rng.choice(subs, len(subs)), len(cols)) for _ in range(B)])
    iref = cols.index(ref)
    rows = []
    for j, c in enumerate(cols):
        x = D[:, j]; dl = (x - D[:, iref])[np.isfinite(x - D[:, iref])]
        p = np.nan if c == ref else min(1.0, 2 * min((dl <= 0).mean(), (dl >= 0).mean()))
        rows.append(dict(method=c, auc=point[c], lo=float(np.nanpercentile(x, 2.5)), hi=float(np.nanpercentile(x, 97.5)),
                         diff=point[c] - point[ref], p_raw=p))
    t = pd.DataFrame(rows); m = t.p_raw.notna()
    t.loc[m, 'p_holm'] = holm(t.loc[m, 'p_raw'].values)
    return t


def personal(res):
    out, n_reps = [], {}
    for src, lab in SOURCES:
        f = os.path.join(res, f'personal_{src}.csv')
        if not os.path.exists(f):
            continue
        df = pd.read_csv(f)
        for tag, fn in (('st_loso', f'stgcn_{src}.csv'), ('st_pers', f'stgcn_personal_{src}.csv')):
            g = os.path.join(res, fn)
            if os.path.exists(g):
                s = pd.read_csv(g)
                if 'variant' in s:
                    s = s[s.variant == ('pers' if tag == 'st_pers' else 'loso')]
                df = df.merge(s[KEY + ['b_stgcn']].rename(columns={'b_stgcn': tag}), on=KEY, how='left')
                assert df[tag].notna().all(), (src, tag)
        cols = [c for c, _ in METHODS if c in df]
        t = boot_table(df, cols, REF); t.insert(0, 'source', lab)
        out.append(t); n_reps[lab] = dict(test=int(len(df)), correct=int(df.correct.sum()),
                                          subjects=int(df.subject.nunique()))
    return pd.concat(out, ignore_index=True), n_reps


def curve(res, src='rehab3d'):
    st = pd.read_csv(os.path.join(res, f'stgcn_curve_{src}.csv'))
    dk = pd.read_csv(os.path.join(res, f'dks_curve_{src}.csv'))
    rows, draws = [], {}
    for v in sorted(dk.variant.unique()):
        n, d = (int(x) for x in v[1:].split('_d'))
        m = dk[dk.variant == v][KEY + ['correct', 'pmix_dks', 'loso_dks']].merge(
            st[st.variant == v][KEY + ['b_stgcn']], on=KEY)
        draws.setdefault(n, []).append(m)
        rows.append(dict(n=n, draw=d, reps=len(m), stgcn=macro(m, 'b_stgcn'), dks_personal=macro(m, 'pmix_dks'),
                         dks_population=macro(m, 'loso_dks')))
    per = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED); summ = []
    cols = ['pmix_dks', 'loso_dks', 'b_stgcn']
    for n, M in sorted(draws.items()):
        subs = np.array(sorted(set().union(*[set(m.subject) for m in M])))
        parts = [_split(m, cols) for m in M]
        pt = {c: float(np.mean([macro(m, c) for m in M])) for c in cols}
        D1, D2 = [], []
        for _ in range(B):
            ss = rng.choice(subs, len(subs))
            v = np.array([_macro_draw(P_, ss, 3) for P_ in parts])
            v = v[np.isfinite(v).all(1)]
            D1.append(np.mean(v[:, 0] - v[:, 2])); D2.append(np.mean(v[:, 1] - v[:, 2]))
        D1, D2 = np.array(D1), np.array(D2)
        p = lambda D: float(min(1.0, 2 * min((D <= 0).mean(), (D >= 0).mean())))
        summ.append(dict(n=n, stgcn=pt['b_stgcn'], dks_personal=pt['pmix_dks'], dks_population=pt['loso_dks'],
                         diff_personal=pt['pmix_dks'] - pt['b_stgcn'], lo_personal=float(np.percentile(D1, 2.5)),
                         hi_personal=float(np.percentile(D1, 97.5)), p_personal=p(D1),
                         diff_population=pt['loso_dks'] - pt['b_stgcn'], p_population=p(D2),
                         reps_min=int(per[per.n == n].reps.min()), reps_max=int(per[per.n == n].reps.max())))
    return pd.DataFrame(summ), per


def figure(panels, out):
    """panels: list of (title, curve table, full-data AUCs at n = 9)."""
    fig, axes = plt.subplots(1, len(panels), figsize=(3.45 * len(panels) / 1.25, 2.35), sharey=True, squeeze=False)
    for ax, (title, cur, full) in zip(axes[0], panels):
        n = list(cur.n) + [9]
        f = lambda c: list(cur[c]) + [full[c]]
        ax.plot(n, f('stgcn'), 'o-', color='#c0392b', lw=1.2, ms=3.5, label='ST-GCN (labeled data of $n$ people)')
        ax.plot(n, f('dks_personal'), 's-', color='#1f5fa8', lw=1.2, ms=3.5, label='DKS, personal reference')
        ax.plot(n, f('dks_population'), '^--', color='#7f8c8d', lw=1, ms=3.5, label='DKS, population reference')
        ax.set_xscale('log', base=2); ax.set_xticks(n); ax.set_xticklabels([str(x) for x in n]); ax.minorticks_off()
        ax.set_xlabel('Other people ($n$)', fontsize=7); ax.set_title(title, fontsize=7.5)
        ax.tick_params(labelsize=6.5); ax.set_ylim(0.55, 0.92); ax.grid(alpha=0.3, lw=0.5)
    axes[0][0].set_ylabel('Macro AUC', fontsize=7)
    axes[0][0].legend(fontsize=5.6, loc='upper left', frameon=False, ncol=1)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_label_efficiency.pdf')); fig.savefig(os.path.join(out, 'fig_label_efficiency.png'), dpi=200)


def main(res, out):
    os.makedirs(out, exist_ok=True)
    tab, n_reps = personal(res)
    tab.to_csv(os.path.join(out, 'table_personal.csv'), index=False)
    cur, per = curve(res)
    cur.to_csv(os.path.join(out, 'table_curve.csv'), index=False); per.to_csv(os.path.join(out, 'table_curve_draws.csv'), index=False)
    def full(src):
        r = tab[tab.source == src].set_index('method').auc
        return dict(stgcn=r['st_loso'], dks_personal=r['pmix_dks'], dks_population=r['loso_dks'])
    panels = [('Motion capture (R24 3D)', cur, full('R24 3D'))]
    lat = {}
    for src in ('rehab3d', 'rehab_c17'):
        f = os.path.join(res, f'latency_personal_{src}.json')
        if os.path.exists(f):
            lat[src] = json.load(open(f))
    extra = {}
    if os.path.exists(os.path.join(res, 'stgcn_curve_rehab_mp17.csv')):
        cm, pm = curve(res, 'rehab_mp17')
        cm.to_csv(os.path.join(out, 'table_curve_mp17.csv'), index=False); pm.to_csv(os.path.join(out, 'table_curve_mp17_draws.csv'), index=False)
        extra['curve_mp17'] = cm.to_dict('records'); print(cm.round(3).to_string())
        panels.append(('MediaPipe video (MP-c17)', cm, full('MP-c17')))
    figure(panels, out)
    json.dump(dict(personal=tab.to_dict('records'), n_reps=n_reps, curve=cur.to_dict('records'), latency=lat, **extra),
              open(os.path.join(out, 'personal_numbers.json'), 'w'), indent=1)
    pd.set_option('display.width', 200)
    print(tab.round(3).to_string()); print(cur.round(3).to_string()); print(n_reps)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
