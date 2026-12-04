"""E3: component specificity under controlled perturbations of correct repetitions.
Correct repetitions of UI-PRMD (Vicon) and REHAB24-6 (mocap 3D) are perturbed at the angle-curve
level and re-scored against a leave-one-subject-out reference.
Usage: python exp_perturb.py <out.csv>"""
import sys, os, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import datasets as D, method as M, evalkit as E
from dks.core import resample
from dks.configs import EXERCISES
warnings.filterwarnings('ignore')

LEVELS = {
    'rom': [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4],             # primary range scaled about its trough
    'tempo': [1.0, 0.5, 0.67, 0.8, 1.25, 1.5, 2.0],          # duration multiplier
    'compensation': [0, 5, 10, 15, 20, 25],                 # deg half-sine added to the compensation angle
    'secondary': [0, 5, 10, 15, 20, 25],                    # deg half-sine added to the secondary angle
    'tremor': [0, 1, 2, 4, 6, 8],                           # deg amplitude, 3 Hz oscillation on the primary
}


def perturb(curves, cfg, kind, lv, fps):
    C = {k: v.copy() for k, v in curves.items()}
    n = len(C[cfg['primary']])
    bump = np.sin(np.linspace(0, np.pi, n))
    p = cfg['primary']
    if kind == 'rom':
        C[p] = C[p].min() + lv * (C[p] - C[p].min())
    elif kind == 'tempo':
        m = max(int(round(n * lv)), 8)
        C = {k: resample(v, m) for k, v in C.items()}
    elif kind == 'compensation':
        C[cfg['comp'][0]] = C[cfg['comp'][0]] + lv * bump
    elif kind == 'secondary':
        C[cfg['secondary'][0]] = C[cfg['secondary'][0]] + lv * bump
    elif kind == 'tremor':
        C[p] = C[p] + lv * np.sin(2 * np.pi * 3.0 * np.arange(n) / fps) * bump
    return C


def main(out):
    trials = D.load_uiprmd(True) + D.load_rehab('3d')
    rows = []
    for ex in sorted({t.exercise for t in trials}):
        cfg = EXERCISES[ex]
        T = [t for t in trials if t.exercise == ex]
        segs = (lambda t: [(0, len(t.J['l_sh']) - 1, t.correct)] if t.dataset == 'UI-PRMD' else t.reps_gt)
        bank = [(t, r) for t in T for r in E.reps_from_trial(t, cfg, segs=segs(t))]
        for s in sorted({r['subject'] for _, r in bank}):
            pool = [r['f'] for _, r in bank if r['subject'] != s and r['correct'] == 1]
            if len(pool) < 5:
                continue
            R = M.build_reference(pool, cfg)
            for t, r in bank:
                if r['subject'] != s or r['correct'] != 1:
                    continue
                curves = {k: r['f'][k]['curve'] for k in M.keys_of(cfg)}
                for kind, lvls in LEVELS.items():
                    for lv in lvls:
                        C = perturb(curves, cfg, kind, lv, t.fps)
                        f = M.rep_features(C, 0, len(C[cfg['primary']]) - 1, t.fps, cfg)
                        c = M.score_rep(f, R)
                        rows.append(dict(dataset=t.dataset, exercise=ex, subject=s, tid=r['tid'], rep=r['rep'],
                                         kind=kind, level=lv, dks=M.overall(c), **c))
        print(ex, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    main(sys.argv[1])
