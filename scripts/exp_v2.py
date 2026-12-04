"""DKS v2 runs: per test repetition, raw deviations for v1 components and the v2 additions, with
global and local (k-nearest) references. Aggregation variants are computed from this table.
Usage: python exp_v2.py <dataset> <out.csv> [k1,k2,...]"""
import sys, os, time, warnings, zlib
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import method as M, method2 as M2, evalkit as E
from dks.configs import EXERCISES
from exp_main import load, gt_segs, is_ref
warnings.filterwarnings('ignore')

KS = []          # local references (k = 20, 40) were tried on UI-PRMD and rejected


def bank_for(T, cfg, R=None):
    out = []
    for t in T:
        TA = M2.trial_angles(t)
        for r in E.reps_from_trial(t, cfg, segs=gt_segs(t) if R is None else None, R=R):
            r['x'] = M2.body_curves(TA, r['s'], r['e'], r['side'])
            r.pop('kp', None)
            out.append(r)
    return out


def run_ex(args):
    ex, T = args
    cfg = EXERCISES[ex]
    dataset = T[0].dataset
    bank = bank_for(T, cfg)
    rows = []
    for s in sorted({t.subject for t in T}):
        pool = [r for r in bank if r['subject'] != s and is_ref(r, dataset)]
        if len(pool) < 5:
            continue
        R = M.build_reference([r['f'] for r in pool], cfg)
        R2 = M2.Ref2(pool, cfg)
        # ablations: DBA template; reference from a single (randomly chosen) other subject
        R_dba = M.build_reference([r['f'] for r in pool], cfg, template='dba')
        subs = sorted({r['subject'] for r in pool})
        one = subs[np.random.default_rng(zlib.crc32(s.encode())).integers(len(subs))]
        pool1 = [r for r in pool if r['subject'] == one]
        pool1 = pool1 if len(pool1) >= 3 else pool
        R_one, R2_one = M.build_reference([r['f'] for r in pool1], cfg), M2.Ref2(pool1, cfg)
        test = (bank_for([t for t in T if t.subject == s], cfg, R=R) if dataset == 'KIMORE'
                else [r for r in bank if r['subject'] == s])
        for r in test:
            row = dict(dataset=dataset, exercise=ex, subject=s, tid=r['tid'], rep=r['rep'], s=r['s'], e=r['e'],
                       correct=r['correct'], clin=r['clin'], group=r['group'])
            for k, v in M.deviations(r['f'], R).items():
                row[f'g_{k}'] = v
            d2, joint = R2.deviations(r)
            row.update({f'g_{k}': v for k, v in d2.items()})
            row['g_posture_joint'] = joint
            for k, v in M.deviations(r['f'], R_dba).items():
                row[f'dba_{k}'] = v
            row.update({f'dba_{k}': v for k, v in d2.items()})          # curve terms do not use the template
            for k, v in M.deviations(r['f'], R_one).items():
                row[f'one_{k}'] = v
            row.update({f'one_{k}': v for k, v in R2_one.deviations(r)[0].items()})
            for K in KS:
                lp = M2.local_pool(r, pool, cfg, min(K, len(pool)))
                RL = M.build_reference([q['f'] for q in lp], cfg)
                for k, v in M.deviations(r['f'], RL).items():
                    row[f'l{K}_{k}'] = v
                d2, _ = M2.Ref2(lp, cfg).deviations(r)
                row.update({f'l{K}_{k}': v for k, v in d2.items()})
            rows.append(row)
    return rows


def main(name, out):
    trials = load(name)
    t0 = time.time()
    exs = sorted({t.exercise for t in trials})
    jobs = [(ex, [t for t in trials if t.exercise == ex]) for ex in exs]
    with Pool(min(4, len(jobs))) as p:
        res = p.map(run_ex, jobs, chunksize=1)
    df = pd.DataFrame([r for rr in res for r in rr])
    df.to_csv(out, index=False)
    print(name, len(df), f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    if len(sys.argv) > 3:
        KS = [int(k) for k in sys.argv[3].split(',') if k]
    main(sys.argv[1], sys.argv[2])
