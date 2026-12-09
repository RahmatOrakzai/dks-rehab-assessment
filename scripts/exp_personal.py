"""Personal reference (evaluation of dks.personal). For each subject and exercise, the first K correct repetitions (in recording order)
are the reference, as if a therapist had watched them at the start of a session; every later repetition of that
subject is a test repetition. Every template method uses the same K repetitions. For comparison, the same test
repetitions are also scored against the usual leave-one-subject-out (LOSO) reference.
Variants: 'pers' = location and scale from the K personal repetitions (with the usual floors);
          'pmix' = location and template from the personal repetitions, scale from the LOSO pool.
Usage: python exp_personal.py <dataset> <out.csv> [K]"""
import sys, os, time, warnings
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import method as M, method2 as M2, evalkit as E, personal as P
from dks.configs import EXERCISES
from exp_main import load, gt_segs, is_ref
warnings.filterwarnings('ignore')
K = 3


def bank_for(T, cfg):
    out = []
    for t in T:
        TA = M2.trial_angles(t)
        for r in E.reps_from_trial(t, cfg, segs=gt_segs(t)):
            r['x'] = M2.body_curves(TA, r['s'], r['e'], r['side'])
            out.append(r)
    return out


def score_all(r, R, R2, refs, cfg):
    c, overall, joint = M2.score_final(r, R, R2)
    da, dk, nc = E.baseline_scores(r, refs, cfg)
    return c, overall, joint, da, dk, nc


def run_ex(args):
    ex, T = args
    cfg = EXERCISES[ex]
    dataset = T[0].dataset
    bank = bank_for(T, cfg)
    rows = []
    for s in sorted({r['subject'] for r in bank}):
        mine = sorted([r for r in bank if r['subject'] == s], key=lambda r: (str(r['tid']), r['rep']))
        cal = [r for r in mine if r['correct'] == 1][:K]
        if len(cal) < K:
            continue
        cal_ids = {(r['tid'], r['rep']) for r in cal}
        test = [r for r in mine if (r['tid'], r['rep']) not in cal_ids]
        pool = [r for r in bank if r['subject'] != s and is_ref(r, dataset)]
        Rq, R2q = P.population_reference(pool, cfg)
        Rp, R2p = P.personal_reference(cal, cfg)
        Rm, R2m = P.personal_reference(cal, cfg, (Rq, R2q))
        rng = np.random.default_rng(0)
        base_q = [pool[i] for i in rng.choice(len(pool), min(120, len(pool)), replace=False)]
        nq, np_ = E.baseline_norms(base_q, cfg), E.baseline_norms(cal, cfg)
        for r in test:
            row = dict(dataset=dataset, exercise=ex, subject=s, tid=r['tid'], rep=r['rep'], s=r['s'], e=r['e'],
                       correct=r['correct'])
            for tag, R, R2, refs, (na, nk) in (('loso', Rq, R2q, base_q, nq), ('pers', Rp, R2p, cal, np_),
                                               ('pmix', Rm, R2m, cal, np_)):
                c, overall, joint, da, dk, nc = score_all(r, R, R2, refs, cfg)
                row[f'{tag}_dks'] = overall
                for k in M2.ALL_COMPONENTS:
                    row[f'{tag}_c_{k}'] = c[k]
                if tag != 'pmix':
                    row[f'{tag}_b_angle_dtw'] = -float(da.min())
                    row[f'{tag}_b_kp_dtw'] = -float(dk.min())
                    row[f'{tag}_b_ncc_kp'] = float(nc.max())
                    row[f'{tag}_b_guo_fused'] = -float((0.2 * dk / nk + 0.8 * da / na).min())
            rows.append(row)
    return rows


def main(name, out):
    trials = load(name)
    t0 = time.time()
    exs = sorted({t.exercise for t in trials})
    with Pool(min(4, len(exs))) as p:
        res = p.map(run_ex, [(ex, [t for t in trials if t.exercise == ex]) for ex in exs], chunksize=1)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(out, index=False)
    print(name, len(df), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 3:
        K = int(sys.argv[3])
    main(sys.argv[1], sys.argv[2])
