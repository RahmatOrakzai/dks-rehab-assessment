"""E3b: joint-level reduced-excursion perturbation, scored by DKS AND by the baselines.
Every joint of a correct repetition is pulled toward its position in the first frame of the repetition,
P' = P0 + alpha (P - P0), and the repetition is re-scored against a leave-one-subject-out reference.
Usage: python exp_perturb_kp.py <out.csv>"""
import sys, os, copy, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import datasets as D, method as M, method2 as M2, evalkit as E
from dks.configs import EXERCISES
from exp_main import MAX_BASE_REFS          # 120 random reference repetitions for the baselines, as in E2
warnings.filterwarnings('ignore')
ALPHAS = [1.0, 0.8, 0.6, 0.4]
rng = np.random.default_rng(0)


def main(out):
    trials = D.load_uiprmd(True) + D.load_rehab('3d')
    rows = []
    for ex in sorted({t.exercise for t in trials}):
        cfg = EXERCISES[ex]
        T = [t for t in trials if t.exercise == ex]
        segs = (lambda t: [(0, len(t.J['l_sh']) - 1, t.correct)] if t.dataset == 'UI-PRMD' else t.reps_gt)
        bank = [(t, r) for t in T for r in M2.add_body_curves(t, E.reps_from_trial(t, cfg, segs=segs(t)))]
        for s in sorted({r['subject'] for _, r in bank}):
            pool = [r for _, r in bank if r['subject'] != s and r['correct'] == 1]
            if len(pool) < 5:
                continue
            R = M.build_reference([r['f'] for r in pool], cfg)
            R2 = M2.Ref2(pool, cfg)
            refs = [pool[i] for i in rng.choice(len(pool), min(MAX_BASE_REFS, len(pool)), replace=False)]  # same cap/selection as E2 (was 60)
            na, nk = E.baseline_norms(refs, cfg)
            test = [(t, r) for t, r in bank if r['subject'] == s and r['correct'] == 1]
            for t, r in test:                            # every correct repetition (was every other one; runtime is small)
                for a in ALPHAS:
                    tp = copy.copy(t)
                    tp.J = {}
                    for k, v in t.J.items():
                        v = v.copy()
                        seg = v[r['s']:r['e'] + 1]
                        v[r['s']:r['e'] + 1] = seg[0] + a * (seg - seg[0])
                        tp.J[k] = v
                    rr = E.reps_from_trial(tp, cfg, segs=[(r['s'], r['e'], 1)])
                    if not rr:
                        continue
                    rr = M2.add_body_curves(tp, rr[:1])[0]
                    c7 = M.score_rep(rr['f'], R)
                    c, overall, _ = M2.score_final(rr, R, R2)
                    da, dk, nc = E.baseline_scores(rr, refs, cfg)
                    rows.append(dict(dataset=t.dataset, exercise=ex, subject=s, tid=r['tid'], rep=r['rep'], alpha=a,
                                     rom=rr['f'][cfg['primary']]['rom'], dks=overall, dks7=M.overall(c7), **c,
                                     b_angle_dtw=-da.min(), b_kp_dtw=-dk.min(), b_ncc_kp=nc.max(),
                                     b_guo_fused=-(0.2 * dk / nk + 0.8 * da / na).min()))
        print(ex, len(rows), flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    main(sys.argv[1])
