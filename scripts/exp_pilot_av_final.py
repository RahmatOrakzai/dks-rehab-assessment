"""E7: external pilot on the 23 Augmented Vision clips with the final, frozen DKS (no tuning on these clips).
Counting, leave-one-clip-out scoring, keypoint-level reduced-ROM perturbation, feedback strings.
Usage: python exp_pilot_av_final.py <Data dir> <labels.xlsx> <out dir>"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import method as M, method2 as M2, evalkit as E
from dks.datasets import Trial
from dks.mp_loader import MPI
from dks.configs import EXERCISES
warnings.filterwarnings('ignore')

DATA, LABELS, OUT = sys.argv[1:4]
EX = {0: 'av_squat', 1: 'av_shoulder_abduction', 2: 'av_slr', 4: 'av_swiss_ball'}


def load(name, ex, alpha=1.0):
    t = json.load(open(os.path.join(DATA, name + '.json')))['timeline']
    L = np.array([[[l['x'] * t['width'], l['y'] * t['height'], l['visibility']] for l in it['landmarks']]
                  for it in t['items']], float)
    P = L[..., :2]
    if alpha != 1.0:
        P = P[0] + alpha * (P - P[0])
    J = {k: P[:, i] for k, i in MPI.items()}
    return Trial('AV', name, ex, name, J, np.array([0, -1.0]), float(t['averageFPS']), np.isfinite(P).all((1, 2)))


lab = pd.read_excel(LABELS)
lab['ex'] = lab['Movement'].map(EX)
rows, sc, pe = [], [], []
for _, r in lab.iterrows():
    cfg = EXERCISES[r.ex]
    t = load(r.Name, r.ex)
    t.correct = int(r['Is Correct'])
    A, _ = M.angles_for(t, cfg)
    rows.append(dict(name=r.Name, ex=r.ex, correct=t.correct, gt=int(r.Reps),
                     dks_self=len(M.segment_reps(A[cfg['primary']], t.fps))))
cnt = pd.DataFrame(rows)
cnt['abs_err'] = (cnt['dks_self'] - cnt['gt']).abs()
print(cnt.to_string()); print('count MAE', cnt.abs_err.mean(), 'exact', (cnt.abs_err == 0).sum(), '/', len(cnt))


def ref_for(r):
    cfg = EXERCISES[r.ex]
    others = lab[(lab.ex == r.ex) & (lab['Is Correct'] == 1) & (lab.Name != r.Name)]
    recs = []
    for n in others.Name:
        t = load(n, r.ex); t.correct = 1
        recs += M2.add_body_curves(t, E.reps_from_trial(t, cfg))
    if len(recs) < 2:
        return None
    return M.build_reference([x['f'] for x in recs], cfg), M2.Ref2(recs, cfg)


for _, r in lab.iterrows():
    cfg = EXERCISES[r.ex]
    RR = ref_for(r)
    if RR is None:
        continue
    R, R2 = RR
    t = load(r.Name, r.ex); t.correct = int(r['Is Correct'])
    reps = M2.add_body_curves(t, E.reps_from_trial(t, cfg, R=R))
    if not reps:
        sc.append(dict(name=r.Name, ex=r.ex, correct=t.correct, n_reps=0, score=0.0, fb='no repetition detected'))
    else:
        out_ = [M2.score_final(x, R, R2) for x in reps]
        comps = [o[0] for o in out_]
        mc = {k: float(np.mean([c[k] for c in comps])) for k in comps[0]}
        sc.append(dict(name=r.Name, ex=r.ex, correct=t.correct, n_reps=len(reps), score=float(np.mean([o[1] for o in out_])),
                       **{f'c_{k}': round(v, 3) for k, v in mc.items()}, fb=M.feedback(mc, cfg, reps[0]['side'], posture_joint=out_[0][2])))
    if t.correct == 1:
        for a in [1.0, 0.7, 0.5, 0.35]:
            tp = load(r.Name, r.ex, alpha=a)
            reps = M2.add_body_curves(tp, E.reps_from_trial(tp, cfg, R=R))
            if not reps:
                pe.append(dict(name=r.Name, ex=r.ex, alpha=a, score=0.0, amplitude=0.0, n_reps=0)); continue
            out_ = [M2.score_final(x, R, R2) for x in reps]
            mc = {k: float(np.mean([o[0][k] for o in out_])) for k in out_[0][0]}
            pe.append(dict(name=r.Name, ex=r.ex, alpha=a, score=float(np.mean([o[1] for o in out_])), amplitude=mc['amplitude'], n_reps=len(reps)))
sc = pd.DataFrame(sc); pe = pd.DataFrame(pe)
pd.set_option('display.width', 250)
print(sc.drop(columns=['fb']).round(3).to_string()); print(sc[['name', 'fb']].to_string())
sa = sc[sc.ex == 'av_shoulder_abduction']
print('Shoulder-abduction AUC:', roc_auc_score(sa.correct, sa.score)); print('All AUC:', roc_auc_score(sc.correct, sc.score))
print(pe.groupby(['ex', 'alpha'])[['score', 'amplitude', 'n_reps']].mean().round(3))
os.makedirs(OUT, exist_ok=True)
cnt.to_csv(f'{OUT}/e7_av_counting.csv', index=False); sc.to_csv(f'{OUT}/e7_av_scores.csv', index=False)
pe.to_csv(f'{OUT}/e7_av_reduced_rom.csv', index=False)
