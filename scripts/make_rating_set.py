"""Clinician rating study: select REHAB24-6 repetitions, cut two-camera clips, and store DKS feedback for each.
Usage: python make_rating_set.py <results dir> <REHAB24-6 dir> <out dir>"""
import sys, os, json, subprocess
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import method as M
from dks.configs import EXERCISES

RES, DATA, OUT = sys.argv[1:4]
os.makedirs(os.path.join(OUT, 'clips'), exist_ok=True)
N_PER, N_REPEAT, PAD = 10, 6, 15          # clips per exercise, repeated clips (intra-rater), padding in frames
rng = np.random.default_rng(2026)
NAMES = {'r_arm_abduction': 'Arm abduction', 'r_arm_vw': 'Arm VW', 'r_pushup': 'Push-up',
         'r_leg_abduction': 'Leg abduction', 'r_lunge': 'Lunge', 'r_squat': 'Squat'}
EXNUM = {'r_arm_abduction': 1, 'r_arm_vw': 2, 'r_pushup': 3, 'r_leg_abduction': 4, 'r_lunge': 5, 'r_squat': 6}
LABEL = {'amplitude': 'Reduced range of motion', 'end_range': 'End position not reached', 'shape': 'Movement path differs',
         'tempo': 'Speed differs', 'smoothness': 'Jerky movement', 'secondary': 'Supporting joint differs',
         'compensation': 'Compensation', 'posture': 'Other body part differs'}

d = pd.read_csv(os.path.join(RES, 'e2_rehab3d.csv'))
seg = pd.read_csv(os.path.join(DATA, 'Segmentation.csv'), sep=';')
seg['rep'] = seg.groupby('video_id').cumcount()
d = d.merge(seg[['video_id', 'rep', 'mocap_erroneous', 'cam17_orientation']].rename(columns={'video_id': 'tid'}), on=['tid', 'rep'])
C = ['amplitude', 'end_range', 'shape', 'tempo', 'smoothness', 'secondary', 'compensation', 'posture']
# calibrated verdict: below the 10th percentile of other subjects' correct repetitions
thr = {}
for (ex, s), g in d.groupby(['exercise', 'subject']):
    thr[(ex, s)] = np.quantile(d[(d.exercise == ex) & (d.subject != s) & (d.correct == 1)].dks, 0.10)
pick = []
for ex in EXNUM:
    g = d[(d.exercise == ex) & (d.mocap_erroneous == 0)]
    for corr in (1, 0):
        h = g[g.correct == corr]
        order = rng.permutation(len(h))
        chosen, subs = [], []
        for i in order:                               # spread over subjects first
            if h.iloc[i].subject not in subs:
                chosen.append(i); subs.append(h.iloc[i].subject)
            if len(chosen) == N_PER // 2:
                break
        for i in order:
            if len(chosen) == N_PER // 2:
                break
            if i not in chosen:
                chosen.append(i)
        pick += [h.iloc[i] for i in chosen]
items = []
for k, r in enumerate(pick):
    cfg = EXERCISES[r.exercise]
    comps = {c: float(r[f'c_{c}']) for c in C}
    worst = min(comps, key=comps.get)
    msg = M.feedback(comps, cfg, r.side, thr=1.01, posture_joint=r.feedback_joint if isinstance(r.feedback_joint, str) else None)
    cid = f'c{k + 1:03d}'
    vid, ex = r.tid, EXNUM[r.exercise]
    s, e = max(int(r.s) - PAD, 0), int(r.e) + PAD
    src = os.path.join(DATA, 'videos', f'Ex{ex}')
    out = os.path.join(OUT, 'clips', f'{cid}.mp4')
    if not os.path.exists(out):
        cmd = ['ffmpeg', '-v', 'error', '-y', '-ss', f'{s / 30:.3f}', '-t', f'{(e - s) / 30:.3f}', '-i', os.path.join(src, f'{vid}-Camera17-30fps.mp4'),
               '-ss', f'{s / 30:.3f}', '-t', f'{(e - s) / 30:.3f}', '-i', os.path.join(src, f'{vid}-Camera18-30fps-transposed.mp4'),
               '-filter_complex', '[0:v]scale=-2:720[a];[1:v]scale=-2:720[b];[a][b]hstack=inputs=2[v]',
               '-map', '[v]', '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '24', '-pix_fmt', 'yuv420p',
               '-movflags', '+faststart', out]
        subprocess.run(cmd, check=True)
    items.append(dict(id=cid, exercise=NAMES[r.exercise], exercise_key=r.exercise, video=vid, rep=int(r.rep),
                      subject=r.subject, correct_label=int(r.correct), view17=r.cam17_orientation,
                      dks=round(float(r.dks), 3), threshold=round(float(thr[(r.exercise, r.subject)]), 3),
                      verdict='Needs correction' if r.dks < thr[(r.exercise, r.subject)] else 'No correction needed',
                      weakest=worst, weakest_label=LABEL[worst], message=msg.split(': ', 1)[-1],
                      message_full=msg, components={c: round(v, 3) for c, v in comps.items()}))
rep_ids = [items[i]['id'] for i in rng.choice(len(items), N_REPEAT, replace=False)]
json.dump(dict(items=items, repeats=rep_ids, labels=LABEL), open(os.path.join(OUT, 'items.json'), 'w'), indent=1)
pd.DataFrame(items).drop(columns='components').to_csv(os.path.join(OUT, 'items_key.csv'), index=False)
print(len(items), 'clips;', 'repeats', rep_ids)
