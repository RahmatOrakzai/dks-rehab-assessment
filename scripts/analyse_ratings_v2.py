"""Clinician rating study analysis, as fixed in rating_study/ANALYSIS_PLAN.md (27 Nov 2026).
Usage: python analyse_ratings_v2.py <rating dir> <results dir> <out dir> <ratings_*.json ...>
<rating dir> holds items.json; <results dir> holds e2_rehab*.csv. Writes summary.json, rho.csv and
per_exercise.csv into <out dir>."""
import sys, os, json, itertools
import numpy as np, pandas as pd
from scipy.stats import spearmanr, rankdata
from sklearn.metrics import cohen_kappa_score, roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks.evalkit import icc_2_1

B, NPERM, SEED = 4000, 5000, 2026
SOURCES = {'rehab3d': '3D mocap', 'rehab_c17': 'cam-17 projection', 'rehab_c18': 'cam-18 projection',
           'rehab_mp17': 'MediaPipe cam 17', 'rehab_mp18': 'MediaPipe cam 18'}
METHODS = ['dks', 'dks_cal', 'sup_lr', 'b_guo_fused', 'b_angle_dtw', 'b_kp_dtw', 'b_ncc_kp']
# unchanged from analyse_ratings.py (fixed before any rating existed)
MATCH = {'amplitude': {'range'}, 'end_range': {'end', 'range'}, 'shape': {'path'}, 'tempo': {'speed'},
         'smoothness': {'jerky'}, 'secondary': {'support'}, 'compensation': {'comp'}, 'posture': {'other_part', 'comp'}}


def load(rdir, files):
    J = json.load(open(os.path.join(rdir, 'items.json')))
    items = pd.DataFrame(J['items']).set_index('id')
    R = []
    for f in files:
        r = json.load(open(f))
        b, fb = r['blind'], r['feedback']
        need = list(items.index) + [i + '_r' for i in J['repeats']]
        miss = [i for i in need if i not in b or any(k not in b[i] for k in ('correct', 'quality', 'error'))]
        missf = [i for i in items.index if i not in fb or any(k not in fb[i] for k in ('verdict', 'named', 'useful'))]
        if miss or missf or not r.get('finished'):
            raise SystemExit(f'{f}: incomplete ({len(miss)} blind, {len(missf)} feedback missing)')
        R.append(r)
    names = [r['rater'] for r in R]
    if len(set(names)) != len(names):
        raise SystemExit('duplicate rater codes')
    return J, items, R


def wspear(x, y, w):
    """Spearman rho with integer multiplicity weights (cluster bootstrap)."""
    x, y, w = np.repeat(x, w), np.repeat(y, w), None
    return spearmanr(x, y)[0]


def within(x, ex):
    """ranks centred within exercise"""
    x = pd.Series(np.asarray(x, float))
    return (x.groupby(ex.values).rank() - x.groupby(ex.values).transform(lambda v: (len(v) + 1) / 2)).values


def main(rdir, res, out, files):
    os.makedirs(out, exist_ok=True)
    J, items, R = load(rdir, files)
    ids = list(items.index)
    raters = [r['rater'] for r in R]
    Bl = {r['rater']: pd.DataFrame(r['blind']).T for r in R}
    Fb = {r['rater']: pd.DataFrame(r['feedback']).T for r in R}
    Q = pd.DataFrame({k: Bl[k].loc[ids].quality.astype(float) for k in raters})
    C = pd.DataFrame({k: Bl[k].loc[ids].correct.astype(int) for k in raters})
    E = pd.DataFrame({k: Bl[k].loc[ids].error.astype(str) for k in raters})
    items['q'] = Q.mean(1)
    cm = C.mean(1)
    items['c_major'] = np.where(cm > 0.5, 1, np.where(cm < 0.5, 0, -1))  # -1 = no majority
    def maj(row):
        v = row.value_counts()
        return v.index[0] if v.iloc[0] > len(row) / 2 else None
    items['err'] = E.apply(maj, axis=1)
    subj = items.subject.values
    usub = np.unique(subj)
    rng = np.random.default_rng(SEED)
    # subject-cluster multiplicity weights shared by all bootstrap statistics
    W = np.zeros((B, len(ids)), int)
    for b in range(B):
        draw = rng.choice(usub, len(usub), replace=True)
        cnt = pd.Series(draw).value_counts()
        W[b] = [cnt.get(s, 0) for s in subj]

    def boot(fn):
        v = np.array([fn(W[b]) for b in range(B)])
        v = v[np.isfinite(v)]
        return v

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]

    S = {'raters': raters, 'n_items': len(ids), 'n_subjects': int(len(usub)), 'B': B,
         'form_versions': {r['rater']: r.get('study') for r in R},
         'started': {r['rater']: r.get('started') for r in R}}
    lab = items.correct_label.values.astype(int)

    # reliability
    rel = {}
    for a, b in itertools.combinations(raters, 2):
        ca, cb = C[a].values, C[b].values
        qa, qb = Q[a].values, Q[b].values
        k = f'{a}_{b}'
        rel[k] = dict(
            agree_correct=float((ca == cb).mean()),
            kappa_correct=float(cohen_kappa_score(ca, cb)),
            kappa_correct_ci=ci(boot(lambda w: cohen_kappa_score(np.repeat(ca, w), np.repeat(cb, w)))),
            wkappa_quality=float(cohen_kappa_score(qa.astype(int), qb.astype(int), weights='quadratic')),
            wkappa_quality_ci=ci(boot(lambda w: cohen_kappa_score(np.repeat(qa, w).astype(int), np.repeat(qb, w).astype(int), weights='quadratic'))),
            icc_quality=float(icc_2_1(qa, qb)),
            icc_quality_ci=ci(boot(lambda w: icc_2_1(np.repeat(qa, w), np.repeat(qb, w)))),
            spearman_quality=float(spearmanr(qa, qb)[0]),
            agree_error=float((E[a].values == E[b].values).mean()),
            mean_quality={a: float(qa.mean()), b: float(qb.mean())})
    S['inter_rater'] = rel
    vs = {}
    for k in raters + ['majority']:
        if k == 'majority':
            m = items.c_major.values >= 0
            c = items.c_major.values[m]; l = lab[m]; w_ = m
        else:
            c, l, w_ = C[k].values, lab, np.ones(len(ids), bool)
        vs[k] = dict(n=int(len(c)), agree=float((c == l).mean()), kappa=float(cohen_kappa_score(c, l)),
                     kappa_ci=ci(boot(lambda w: cohen_kappa_score(np.repeat(c, w[w_]), np.repeat(l, w[w_])))),
                     called_incorrect_of_labelled_correct=int(((c == 0) & (l == 1)).sum()),
                     called_correct_of_labelled_incorrect=int(((c == 1) & (l == 0)).sum()))
    S['vs_dataset_label'] = vs
    S['n_no_majority_correct'] = int((items.c_major < 0).sum())
    intra = {}
    for k in raters:
        rep = J['repeats']
        a = Bl[k].loc[rep].quality.astype(float).values
        b = Bl[k].loc[[i + '_r' for i in rep]].quality.astype(float).values
        bs = [icc_2_1(a[i], b[i]) for i in (rng.integers(0, len(a), (B, len(a))))]
        bs = np.array(bs); bs = bs[np.isfinite(bs)]
        intra[k] = dict(n=len(rep), icc_quality=float(icc_2_1(a, b)), icc_quality_ci=ci(bs),
                        correct_same=float((Bl[k].loc[rep].correct.values == Bl[k].loc[[i + '_r' for i in rep]].correct.values).mean()),
                        error_same=float((Bl[k].loc[rep].error.values == Bl[k].loc[[i + '_r' for i in rep]].error.values).mean()))
    S['intra_rater_short_interval'] = intra

    # scores vs clinicians
    rows, pex = [], []
    cmp = []
    ex = items.exercise
    for src, name in SOURCES.items():
        d = pd.read_csv(os.path.join(res, f'e2_{src}.csv'))
        m = items.reset_index()[['id', 'video', 'rep', 'exercise', 'subject', 'q', 'c_major']].merge(
            d[['tid', 'rep'] + METHODS], left_on=['video', 'rep'], right_on=['tid', 'rep'], how='left').set_index('id').loc[ids]
        if m[METHODS].isna().any().any():
            S.setdefault('missing_scores', {})[src] = m[METHODS].isna().sum().to_dict()
        q = m.q.values
        qw = within(q, ex)
        keep = m.c_major.values >= 0
        bq = {}
        for meth in METHODS:
            x = m[meth].values
            ok = np.isfinite(x)
            r0 = spearmanr(x[ok], q[ok])[0]
            bs = boot(lambda w: wspear(x[ok], q[ok], w[ok]))
            bq[meth] = np.array([wspear(x[ok], q[ok], W[b][ok]) for b in range(B)])
            xw = within(np.where(ok, x, np.nanmedian(x)), ex)
            auc = roc_auc_score(m.c_major.values[keep & ok], x[keep & ok])
            rows.append(dict(source=src, source_name=name, method=meth, rho=r0, rho_lo=ci(bs)[0], rho_hi=ci(bs)[1],
                             rho_within=spearmanr(xw, qw)[0], auc_majority=auc, n=int(ok.sum())))
            for e_, g in m.groupby('exercise'):
                gx = g[meth].values
                pex.append(dict(source=src, method=meth, exercise=e_, rho=spearmanr(gx, g.q.values)[0], n=len(g)))
        for meth in METHODS[1:]:
            dd = bq['dks'] - bq[meth]
            dd = dd[np.isfinite(dd)]
            r_d = [r for r in rows if r['source'] == src]
            obs = [r['rho'] for r in r_d if r['method'] == 'dks'][0] - [r['rho'] for r in r_d if r['method'] == meth][0]
            p = 2 * min((dd <= 0).mean(), (dd >= 0).mean())
            cmp.append(dict(source=src, method=meth, diff=obs, lo=ci(dd)[0], hi=ci(dd)[1], p=min(1.0, p)))
    T = pd.DataFrame(rows)
    Cm = pd.DataFrame(cmp)
    # Holm over all comparisons
    o = np.argsort(Cm.p.values)
    adj = np.empty(len(o)); run = 0
    for rank, i in enumerate(o):
        run = max(run, min(1, (len(o) - rank) * Cm.p.values[i]))
        adj[i] = run
    Cm['p_holm'] = adj
    T.to_csv(os.path.join(out, 'rho.csv'), index=False)
    Cm.to_csv(os.path.join(out, 'dks_vs_methods.csv'), index=False)
    pd.DataFrame(pex).to_csv(os.path.join(out, 'per_exercise.csv'), index=False)

    # per-rater rho (sensitivity: PT1 used a differently labelled scale)
    pr = []
    for k in raters:
        for src in SOURCES:
            d = pd.read_csv(os.path.join(res, f'e2_{src}.csv'))
            m = items.reset_index()[['id', 'video', 'rep']].merge(d[['tid', 'rep'] + METHODS], left_on=['video', 'rep'],
                                                                  right_on=['tid', 'rep']).set_index('id').loc[ids]
            for meth in METHODS:
                pr.append(dict(rater=k, source=src, method=meth, rho=spearmanr(m[meth], Q[k].values, nan_policy='omit')[0]))
    pd.DataFrame(pr).to_csv(os.path.join(out, 'rho_per_rater.csv'), index=False)

    # feedback: blind localisation
    inc = items[items.err.notna() & ~items.err.isin(['none', 'other'])]
    hit = np.array([e in MATCH[w] for w, e in zip(inc.weakest, inc.err)])
    prng = np.random.default_rng(SEED + 1)
    perm = []
    for _ in range(NPERM):
        wk = inc.weakest.copy()
        for e_, idx in inc.groupby('exercise').groups.items():
            wk.loc[idx] = prng.permutation(wk.loc[idx].values)
        perm.append(np.mean([e in MATCH[w] for w, e in zip(wk, inc.err)]))
    perm = np.array(perm)
    S['feedback_blind'] = dict(n=int(len(inc)), n_no_majority_error=int(items.err.isna().sum()),
                               n_none=int((items.err == 'none').sum()), match=float(hit.mean()) if len(hit) else None,
                               chance=float(perm.mean()), p_one_sided=float((perm >= hit.mean()).mean()) if len(hit) else None)
    # Part 2, descriptive, crossed with the same rater's blind answers
    p2 = {}
    for k in raters:
        f = Fb[k].loc[ids]
        b = Bl[k].loc[ids]
        conc = (b.correct.astype(int).values == (items.verdict == "No correction needed").astype(int).values)
        own_hit = np.array([e in MATCH[w] for w, e in zip(items.weakest, b.error.astype(str))])
        vag = f.verdict.astype(int).values
        nm = f.named.astype(int).values
        p2[k] = dict(verdict_agree=float(vag.mean()),
                     verdict_agree_when_blind_concordant=float(vag[conc].mean()) if conc.any() else None,
                     verdict_agree_when_blind_discordant=float(vag[~conc].mean()) if (~conc).any() else None,
                     n_blind_discordant=int((~conc).sum()),
                     named_main=float((nm == 2).mean()),
                     named_main_when_blind_no_error=float((nm[b.error.values == 'none'] == 2).mean()) if (b.error.values == 'none').any() else None,
                     named_main_when_blind_error_matched=float((nm[own_hit] == 2).mean()) if own_hit.any() else None,
                     named_main_when_blind_error_differed=float((nm[(~own_hit) & (b.error.values != 'none')] == 2).mean()),
                     useful_mean=float(f.useful.astype(float).mean()))
    S['feedback_part2_unblinded'] = p2
    S['config_review'] = {r['rater']: {e: v.get('agree') for e, v in r['config'].items()} for r in R}
    json.dump(S, open(os.path.join(out, 'summary.json'), 'w'), indent=1, default=float)
    print(json.dumps({k: v for k, v in S.items() if k not in ('config_review',)}, indent=1, default=float))
    print(T.round(3).to_string())
    print(Cm.round(3).to_string())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
