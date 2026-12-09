"""ST-GCN extensions for the personal-reference (E9) and label-efficiency questions, REHAB24-6.
Uses the unchanged ST-GCN of exp_stgcn.py (same architecture, hyperparameters, preprocessing, seed).

Modes
  personal : test reps = E9 test reps (each subject's first K=3 correct reps per exercise removed).
             'loso'  : trained on the other subjects (as in the paper);
             'pers'  : the same, plus the test subject's K calibration reps (label correct), oversampled x OVS.
  curve    : LOSO test on all reps of the test subject; trained on n randomly chosen other subjects
             (n in NS, R random draws each, fixed seeds).
Usage: python exp_stgcn_ext.py <dataset> <mode> <out.csv> [n_workers]"""
import sys, os, time, itertools
import numpy as np, pandas as pd
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_stgcn as S

K, OVS = 3, 10
NS, R = [1, 2, 4], 3


def cal_ids(recs):
    """Same rule as exp_personal.run_ex: per subject and exercise, first K correct reps by (str(tid), rep)."""
    out, skip = set(), set()
    for (ex, s), g in itertools.groupby(sorted(recs, key=lambda r: (r['exercise'], r['subject'])),
                                       key=lambda r: (r['exercise'], r['subject'])):
        mine = sorted(g, key=lambda r: (str(r['tid']), r['rep']))
        cal = [r for r in mine if r['correct'] == 1][:K]
        if len(cal) < K:
            skip.add((ex, s)); continue
        out |= {(ex, s, r['tid'], r['rep']) for r in cal}
    return out, skip


def key(r):
    return (r['exercise'], r['subject'], r['tid'], r['rep'])


def job(tr, te, exi, n_ex):
    return (np.stack([r['X'] for r in tr]), [exi[r['exercise']] for r in tr],
            np.array([r['correct'] for r in tr], float),
            np.stack([r['X'] for r in te]), [exi[r['exercise']] for r in te], n_ex, False)


def main(name, mode, outp, nw):
    t0 = time.time()
    recs = S.build(name)
    exs = sorted({r['exercise'] for r in recs}); exi = {e: i for i, e in enumerate(exs)}
    subs = sorted({r['subject'] for r in recs})
    jobs, meta = [], []
    if mode == 'personal':
        cal, skip = cal_ids(recs)
        for s in subs:
            others = [r for r in recs if r['subject'] != s]
            te = [r for r in recs if r['subject'] == s and key(r) not in cal and (r['exercise'], s) not in skip]
            mycal = [r for r in recs if r['subject'] == s and key(r) in cal]
            if not te:
                continue
            jobs.append(job(others, te, exi, len(exs))); meta.append(('loso', te))
            jobs.append(job(others + mycal * OVS, te, exi, len(exs))); meta.append(('pers', te))
    else:
        for s in subs:
            others = sorted({r['subject'] for r in recs} - {s})
            te = [r for r in recs if r['subject'] == s]
            for n in NS:
                for d in range(R if n < len(others) else 1):
                    rng = np.random.default_rng(1000 * d + n + 17 * subs.index(s))
                    pick = set(rng.choice(others, n, replace=False))
                    tr = [r for r in recs if r['subject'] in pick]
                    if len({r['correct'] for r in tr}) < 2:
                        continue
                    jobs.append(job(tr, te, exi, len(exs))); meta.append((f'n{n}_d{d}', te))
    print(name, mode, len(jobs), 'fits', f'{time.time() - t0:.0f}s build', flush=True)
    with Pool(nw) as p:
        preds = p.map(S.fit_predict, jobs, chunksize=1)
    rows = [dict(variant=v, exercise=r['exercise'], subject=r['subject'], tid=r['tid'], rep=r['rep'],
                 correct=r['correct'], b_stgcn=float(x))
            for (v, te), pr in zip(meta, preds) for r, x in zip(te, pr)]
    pd.DataFrame(rows).to_csv(outp, index=False)
    print(name, mode, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2)
