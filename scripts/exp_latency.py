"""E6: computational cost on one CPU core. Pose inference time comes from the MediaPipe run (per frame);
the DKS cost is measured here per frame (angles + filtering of a whole recording) and per repetition
(features + seven components against a built reference).
Usage: python exp_latency.py <mp dir> <out.json>"""
import sys, os, glob, json, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import datasets as D, method as M, evalkit as E
from dks.configs import EXERCISES

mp_dir, out = sys.argv[1], sys.argv[2]
ms = np.concatenate([np.load(f)['ms'] for f in glob.glob(os.path.join(mp_dir, '*', '*.npz'))])
T = D.load_rehab('3d')
res = dict(mediapipe_ms_per_frame=dict(mean=float(ms.mean()), median=float(np.median(ms)), p95=float(np.percentile(ms, 95)),
                                       n_frames=int(len(ms))))
ang, rep_t, frames = [], [], 0
for t in T[:30]:
    cfg = EXERCISES[t.exercise]
    t0 = time.perf_counter()
    A, side = M.angles_for(t, cfg)
    ang.append(time.perf_counter() - t0); frames += len(A[cfg['primary']])
    reps = E.reps_from_trial(t, cfg, segs=t.reps_gt)
    R = M.build_reference([r['f'] for r in reps], cfg)
    for r in reps:
        t0 = time.perf_counter()
        f = M.rep_features(A, r['s'], r['e'], t.fps, cfg)
        c = M.score_rep(f, R); M.overall(c); M.feedback(c, cfg, side)
        rep_t.append(time.perf_counter() - t0)
res['dks_angles_ms_per_frame'] = 1000 * sum(ang) / frames
res['dks_scoring_ms_per_rep'] = dict(mean=1000 * float(np.mean(rep_t)), p95=1000 * float(np.percentile(rep_t, 95)), n=len(rep_t))
res['cpu'] = os.popen('lscpu | grep "Model name"').read().strip()
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps(res, indent=1))
