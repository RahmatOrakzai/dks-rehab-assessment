"""E1/E2/E8: leave-one-subject-out scoring on KIMORE, UI-PRMD (Vicon) and REHAB24-6 (mocap 3D or 2D).
Writes one row per test repetition with DKS components, ablations, baselines and supervised scores.
Usage: python exp_main.py <dataset: uiprmd|rehab3d|rehab_c17|rehab_c18|kimore|rehab_mp17|rehab_mp18> <out.csv>"""
import sys, os, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import datasets as D, method as M, evalkit as E
from dks.configs import EXERCISES
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
warnings.filterwarnings('ignore')

MAX_BASE_REFS = 120
rng = np.random.default_rng(0)


def load(name):
    if name == 'uiprmd':
        return D.load_uiprmd(True)
    if name == 'kimore':
        return D.load_kimore()
    if name.startswith('rehab_mp'):
        from dks.mp_loader import load_rehab_mp
        return load_rehab_mp('c' + name[-2:])
    return D.load_rehab({'rehab3d': '3d', 'rehab_c17': 'c17', 'rehab_c18': 'c18'}[name])


def gt_segs(t):
    if t.dataset == 'UI-PRMD':
        return [(0, len(next(iter(t.J.values()))) - 1, t.correct)]
    if t.dataset == 'REHAB24-6':
        return t.reps_gt
    return None


def is_ref(r, dataset):
    return (r['group'] == 'Expert') if dataset == 'KIMORE' else (r['correct'] == 1)


def main(name, out):
    trials = load(name)
    rows = []
    t0 = time.time()
    for ex in sorted({t.exercise for t in trials}):
        cfg = EXERCISES[ex]
        T = [t for t in trials if t.exercise == ex]
        dataset = T[0].dataset
        bank = [r for t in T for r in E.reps_from_trial(t, cfg, segs=gt_segs(t))]   # KIMORE: own-range segmentation
        subjects = sorted({t.subject for t in T})
        for s in subjects:
            pool = [r for r in bank if r['subject'] != s and is_ref(r, dataset)]
            if len(pool) < 5:
                continue
            R = M.build_reference([r['f'] for r in pool], cfg)
            R_dba = M.build_reference([r['f'] for r in pool], cfg, template='dba')
            ref_subj = sorted({r['subject'] for r in pool})
            one = ref_subj[rng.integers(len(ref_subj))]
            R_one = M.build_reference([r['f'] for r in pool if r['subject'] == one] or [r['f'] for r in pool], cfg)
            if dataset == 'KIMORE':      # test trials segmented with the reference (ROM, period)
                test = [r for t in T if t.subject == s for r in E.reps_from_trial(t, cfg, R=R)]
            else:
                test = [r for r in bank if r['subject'] == s]
            if not test:
                continue
            base_refs = [pool[i] for i in rng.choice(len(pool), min(MAX_BASE_REFS, len(pool)), replace=False)]
            na, nk = E.baseline_norms(base_refs, cfg)
            # ---- supervised references, trained on the other subjects only
            train = [r for r in bank if r['subject'] != s]
            Xtr = np.array([E.raw_feature_vector(r, R) for r in train])
            Ztr = np.nan_to_num(np.array([[-np.log(max(c, 1e-3)) for c in M.score_rep(r['f'], R).values()] for r in train]), nan=0.0)
            sup = cal = None
            if dataset == 'KIMORE':
                ytr = np.array([r['clin'] for r in train], float)
                okm = np.isfinite(ytr)
                if okm.sum() > 10:
                    sup = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10.0)).fit(Xtr[okm], ytr[okm])
                    cal = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), Ridge(alpha=10.0)).fit(Ztr[okm], ytr[okm])
            else:
                ytr = np.array([r['correct'] for r in train])
                if len(np.unique(ytr)) == 2:
                    sup = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xtr, ytr)
                    cal = E.fit_nonneg_logistic(Ztr, ytr)
            for r in test:
                comps = M.score_rep(r['f'], R)
                dev = M.deviations(r['f'], R)
                row = dict(dataset=dataset, exercise=ex, subject=s, tid=r['tid'], rep=r['rep'], s=r['s'], e=r['e'],
                           correct=r['correct'], clin=r['clin'], group=r['group'], side=r['side'],
                           n_ref=len(pool), dks=M.overall(comps),
                           dks_dba=M.overall(M.score_rep(r['f'], R_dba)),
                           dks_oneref=M.overall(M.score_rep(r['f'], R_one)),
                           dks_mean=float(np.mean(list(comps.values()))),
                           dks_min=float(np.min(list(comps.values()))),
                           feedback=M.feedback(comps, cfg, r['side']),
                           rom=r['f'][cfg['primary']]['rom'], dur=r['f']['_dur'])
                for k in M.COMPONENTS:
                    row[f'c_{k}'] = comps[k]
                    row[f'd_{k}'] = dev[k]
                    row[f'abl_no_{k}'] = M.overall(comps, drop=(k,))
                row['abl_shape_only'] = comps['shape']
                da, dk, nc = E.baseline_scores(r, base_refs, cfg)
                row['b_angle_dtw'] = -float(da.min())
                row['b_kp_dtw'] = -float(dk.min())
                row['b_ncc_kp'] = float(nc.max())
                row['b_guo_fused'] = -float((0.2 * dk / nk + 0.8 * da / na).min())
                x = E.raw_feature_vector(r, R)[None]
                z = np.array([[-np.log(max(c, 1e-3)) for c in comps.values()]])
                if sup is not None:
                    row['sup_lr'] = float(sup.predict(x)[0] if dataset == 'KIMORE' else sup.predict_proba(x)[0, 1])
                    row['dks_cal'] = float(cal.predict(z)[0] if dataset == 'KIMORE'
                                           else 1 / (1 + np.exp(-(cal[0] + z[0] @ cal[1:]))))
                rows.append(row)
        print(f'{ex}: {len([r for r in rows if r["exercise"] == ex])} test reps, {time.time() - t0:.0f}s', flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
