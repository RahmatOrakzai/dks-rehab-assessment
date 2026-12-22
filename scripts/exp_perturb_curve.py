"""Specificity of the shape and posture components under controlled perturbations of correct repetitions.
Complements exp_perturb.py, with the same repetitions and leave-one-subject-out population reference, but with
the complete final score (whole secondary curves and posture included).
  shape:   the primary curve is time-warped by replacing the relative time tau in [0, 1] by tau**g, which keeps
           its range and duration;
  posture: a half-sine deviation (degrees) is added to the trunk lean, in the exercises that do not configure it.
Usage: python scripts/exp_perturb_curve.py <out.csv>"""
import sys, os, copy, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import datasets as D, method as M, method2 as M2, evalkit as E
from dks.configs import EXERCISES
warnings.filterwarnings('ignore')

LEVELS = {'shape': [1.0, 1.5, 2.0, 2.5, 3.0], 'posture': [0, 5, 10, 15, 20, 25]}


def warp(v, g):
    tau = np.linspace(0, 1, len(v))
    return np.interp(tau ** g, tau, v)


def main(out):
    trials = D.load_uiprmd(True) + D.load_rehab('3d')
    rows = []
    for ex in sorted({t.exercise for t in trials}):
        cfg = EXERCISES[ex]; p = cfg['primary']
        T = [t for t in trials if t.exercise == ex]
        segs = (lambda t: [(0, len(t.J['l_sh']) - 1, t.correct)] if t.dataset == 'UI-PRMD' else t.reps_gt)
        bank = [(t, r) for t in T for r in M2.add_body_curves(t, E.reps_from_trial(t, cfg, segs=segs(t))) if r['correct'] == 1]
        for s in sorted({r['subject'] for _, r in bank}):
            pool = [r for _, r in bank if r['subject'] != s]
            if len(pool) < 5:
                continue
            R, R2 = M.build_reference([r['f'] for r in pool], cfg), M2.Ref2(pool, cfg)
            for t, r in bank:
                if r['subject'] != s:
                    continue
                base = {k: r['f'][k]['curve'] for k in M.keys_of(cfg)}
                for kind, levels in LEVELS.items():
                    if kind == 'posture' and 'trunk_lean' not in R2.post:
                        continue
                    for lv in levels:
                        q = dict(r)
                        if kind == 'shape':
                            C = {k: v.copy() for k, v in base.items()}
                            C[p] = warp(C[p], lv)
                            q['f'] = M.rep_features(C, 0, len(C[p]) - 1, t.fps, cfg)
                        else:
                            q['f'] = M.rep_features(base, 0, len(base[p]) - 1, t.fps, cfg)
                            q['x'] = dict(r['x'])
                            q['x']['trunk_lean'] = r['x']['trunk_lean'] + lv * np.sin(np.linspace(0, np.pi, len(r['x']['trunk_lean'])))
                        c, overall, _ = M2.score_final(q, R, R2)
                        rows.append(dict(dataset=t.dataset, exercise=ex, subject=s, tid=r['tid'], rep=r['rep'],
                                         kind=kind, level=lv, dks=overall, **c))
        print(ex, len(rows), flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(out, index=False, float_format='%.6f')
    m = d.groupby(['kind', 'level'])[list(M2.ALL_COMPONENTS) + ['dks']].mean()
    print((m.xs('shape').iloc[0] - m.xs('shape')).round(3).to_string())
    print((m.xs('posture').iloc[0] - m.xs('posture')).round(3).to_string())


if __name__ == '__main__':
    main(sys.argv[1])
