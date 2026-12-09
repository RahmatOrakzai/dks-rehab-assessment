"""Computational cost of DKS with a personal reference, on one CPU core.
Measures (1) building the personal reference from three repetitions, (2) scoring one repetition (features,
whole-body curves, components, score and message) and (3) the per-frame cost of streaming (dks.realtime), on
REHAB24-6 recordings. Usage: python exp_latency_personal.py <dataset> <out.json>   (rehab3d or rehab_c17)"""
import sys, os, json, time, platform
os.environ.setdefault('OMP_NUM_THREADS', '1')
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import load, gt_segs
from dks import evalkit as E, method as M, method2 as M2, personal as P
from dks.configs import EXERCISES
from dks.realtime import StreamingDKS


def main(name, out):
    T = load(name)
    build, rep, frame = [], [], []
    for ex in sorted({t.exercise for t in T}):
        cfg = EXERCISES[ex]
        TT = [t for t in T if t.exercise == ex]
        bank = [r for t in TT for r in M2.add_body_curves(t, E.reps_from_trial(t, cfg, segs=gt_segs(t)))]
        test = TT[0]
        pool = [r for r in bank if r['subject'] != test.subject and r['correct'] == 1]
        pop = P.population_reference(pool, cfg)
        mine = [r for r in bank if r['tid'] == test.tid]
        cal = [r for r in mine if r['correct'] == 1][:P.K_DEFAULT]
        for _ in range(5):
            t0 = time.perf_counter(); R, R2 = P.personal_reference(cal, cfg, pop); build.append(time.perf_counter() - t0)
        A, _ = M.angles_for(test, cfg)
        TA = M2.trial_angles(test)
        for r in mine:
            t0 = time.perf_counter()
            rec = dict(side=r['side'], f=M.rep_features(A, r['s'], r['e'], test.fps, cfg))
            rec['x'] = M2.body_curves(TA, r['s'], r['e'], rec['side'])
            P.score(rec, R, R2, cfg)
            rep.append(time.perf_counter() - t0)
        st = StreamingDKS(ex, fps=test.fps, dim=len(test.up), up=test.up, population=pop)
        for i in range(len(test.J['l_sh'])):
            t0 = time.perf_counter(); st.push({k: test.J[k][i] for k in test.J}); frame.append(time.perf_counter() - t0)
    ms = lambda v: dict(mean=1000 * float(np.mean(v)), median=1000 * float(np.median(v)),
                        p95=1000 * float(np.percentile(v, 95)), max=1000 * float(np.max(v)), n=len(v))
    res = dict(dataset=name, personal_reference_build_ms=ms(build), scoring_ms_per_repetition=ms(rep),
               streaming_ms_per_frame=ms(frame), cpu=platform.processor() or os.popen(
                   'lscpu | grep "Model name"').read().strip(), threads=1)
    json.dump(res, open(out, 'w'), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
