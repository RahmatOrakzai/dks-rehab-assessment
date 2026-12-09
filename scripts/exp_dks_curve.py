"""E9: personal calibration. For each subject and exercise, the first K correct repetitions (in recording order)
are the reference, as if a therapist had watched them at the start of a session; every later repetition of that
subject is a test repetition. Every template method uses the same K repetitions. For comparison, the same test
repetitions are also scored against the usual leave-one-subject-out (LOSO) reference.
Variants: 'pers' = location and scale from the K personal repetitions (with the usual floors);
          'pmix' = location and template from the personal repetitions, scale from the LOSO pool.
Usage: python exp_personal.py <dataset> <out.csv> [K]"""
import sys, os, time, warnings, copy
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import method as M, method2 as M2, evalkit as E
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


def mix(Rp, Rq, R2p, R2q, pers):
    """Personal location/template with the LOSO pool's scale."""
    R, R2 = copy.deepcopy(Rp), copy.deepcopy(R2p)
    for name in ('rom', 'peak', 'trough', 'absmax'):
        st, sq = getattr(R, name), getattr(Rq, name)
        for k in st:
            st[k] = (st[k][0], sq[k][1])
    R.shape_d, R.logdur, R.sparc = ((getattr(R, n)[0], getattr(Rq, n)[1]) for n in ('shape_d', 'logdur', 'sparc'))
    for k in R2.stat:
        if k in R2q.stat:
            R2.stat[k] = (R2.stat[k][0], R2q.stat[k][1])
    Zs = [R2._post_zs(r) for r in pers]
    for m, fn in M2.POOL.items():
        R2.post_ref[m] = (float(np.median([fn(z) for z in Zs])), R2q.post_ref[m][1])
    return R, R2


def score_all(r, R, R2, refs, cfg):
    c, overall, joint = M2.score_final(r, R, R2)
    da, dk, nc = E.baseline_scores(r, refs, cfg)
    return c, overall, joint, da, dk, nc


def run_ex(args):
    ex, T, n, d, SUBS = args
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
        others = [x for x in SUBS if x != s]
        rng0 = np.random.default_rng(1000 * d + n + 17 * SUBS.index(s))
        pick = set(rng0.choice(others, n, replace=False)) if n < len(others) else set(others)
        pool = [r for r in bank if r['subject'] in pick and is_ref(r, dataset)]
        if len(pool) < 3:
            continue
        Rq, R2q = M.build_reference([r['f'] for r in pool], cfg), M2.Ref2(pool, cfg)
        Rp, R2p = M.build_reference([r['f'] for r in cal], cfg), M2.Ref2(cal, cfg)
        Rm, R2m = mix(Rp, Rq, R2p, R2q, cal)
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


def main(name, out):  # curve draws: same seeds as exp_stgcn_ext.py
    trials = load(name)
    SUBS = sorted({t.subject for t in trials})
    t0 = time.time()
    exs = sorted({t.exercise for t in trials})
    with Pool(min(4, len(exs))) as p:
        res = []
        for n in (1, 2, 4):
            for d in range(3):
                rr = p.map(run_ex, [(ex, [t for t in trials if t.exercise == ex], n, d, SUBS) for ex in exs], chunksize=1)
                res += [dict(r, variant=f'n{n}_d{d}') for x in rr for r in x]
    df = pd.DataFrame(res)
    df.to_csv(out, index=False)
    print(name, len(df), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 3:
        K = int(sys.argv[3])
    main(sys.argv[1], sys.argv[2])
