"""Add one example clip per exercise and build the self-contained rating package (index.html + clips/).
Usage: python build_rating_package.py <results dir> <REHAB24-6 dir> <rating dir>"""
import sys, os, json, hashlib, base64, time, subprocess, shutil
import numpy as np, pandas as pd
RES, DATA, OUT = sys.argv[1:4]
J = json.load(open(os.path.join(OUT, 'items.json')))
EXNUM = {'Arm abduction': ('r_arm_abduction', 1), 'Arm VW': ('r_arm_vw', 2), 'Push-up': ('r_pushup', 3),
         'Leg abduction': ('r_leg_abduction', 4), 'Lunge': ('r_lunge', 5), 'Squat': ('r_squat', 6)}
CFG = {'Arm abduction': ('Shoulder elevation (arm-trunk angle)', 'Elbow flexion', 'Trunk side-lean'),
       'Arm VW': ('Elbow flexion (both arms)', 'Shoulder elevation', 'Trunk forward lean'),
       'Push-up': ('Elbow flexion (both arms)', 'Hip angle (body line)', 'Knee flexion'),
       'Leg abduction': ('Hip angle (trunk-thigh)', 'Knee flexion', 'Trunk side-lean'),
       'Lunge': ('Front knee flexion', 'Hip flexion', 'Trunk forward lean'),
       'Squat': ('Knee flexion (both legs)', 'Hip flexion', 'Trunk side-lean')}
d = pd.read_csv(os.path.join(RES, 'e2_rehab3d.csv'))
seg = pd.read_csv(os.path.join(DATA, 'Segmentation.csv'), sep=';')
seg['rep'] = seg.groupby('video_id').cumcount()
d = d.merge(seg[['video_id', 'rep', 'mocap_erroneous']].rename(columns={'video_id': 'tid'}), on=['tid', 'rep'])
used = {(x['video'], x['rep']) for x in J['items']}
ref = {}
for name, (key, ex) in EXNUM.items():
    g = d[(d.exercise == key) & (d.correct == 1) & (d.mocap_erroneous == 0)]
    g = g[[(t, r) not in used for t, r in zip(g.tid, g.rep)]]
    r = g.loc[(g.dks - g.dks.median()).abs().idxmax() if False else g.dks.idxmax()]   # clearest correct example
    rid = f'ref{ex}'
    out = os.path.join(OUT, 'clips', rid + '.mp4')
    if not os.path.exists(out):
        src = os.path.join(DATA, 'videos', f'Ex{ex}')
        s, e = max(int(r.s) - 15, 0), int(r.e) + 15
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', f'{s / 30:.3f}', '-t', f'{(e - s) / 30:.3f}', '-i', os.path.join(src, f'{r.tid}-Camera17-30fps.mp4'),
                        '-ss', f'{s / 30:.3f}', '-t', f'{(e - s) / 30:.3f}', '-i', os.path.join(src, f'{r.tid}-Camera18-30fps-transposed.mp4'),
                        '-filter_complex', '[0:v]scale=-2:720[a];[1:v]scale=-2:720[b];[a][b]hstack=inputs=2[v]',
                        '-map', '[v]', '-an', '-c:v', 'libx264', '-preset', 'medium', '-crf', '24', '-pix_fmt', 'yuv420p',
                        '-movflags', '+faststart', out], check=True)
    ref[name] = rid
    print(name, r.tid, r.rep, r.subject)
PLAIN = [('shoulder elev', 'arm elevation'), ('elbow flex', 'elbow bend'), ('knee flex', 'knee bend'),
         ('hip flex', 'hip angle'), ('forearm yaw', 'forearm rotation'), ('forearm vert', 'forearm angle'),
         ('trunk tilt', 'trunk side-lean'), ('trunk flex', 'trunk forward lean'), ('trunk lean', 'trunk lean'),
         ('trunk rot', 'trunk rotation'), ('pelvis yaw', 'pelvis rotation'), ('shoulder yaw', 'shoulder-line rotation'),
         ('same-side', 'same-side'), ('other-side', 'opposite-side')]


def plain(m):
    for a_, b_ in PLAIN:
        m = m.replace(a_, b_)
    m = m.replace('compensatory movement at the trunk side-lean', 'the trunk leans to the side')
    m = m.replace('compensatory movement at the trunk forward lean', 'the trunk leans forward')
    return m[0].upper() + m[1:]


for x in J['items']:
    x['message_plain'] = plain(x['message_full'])
# 27 Nov 2026 (for raters after PT3): clip files get random names (ids were ordered by label), and the system
# output is not readable in the page source during Part 1 (base64, decoded only in Part 2). Questions, scale,
# clips and order are unchanged, so later raters stay comparable with PT1 and PT3.
SYS = ('verdict', 'weakest_label', 'message_full', 'components')
HIDE = ('correct_label', 'subject', 'video', 'rep', 'dks', 'threshold', 'verdict', 'weakest', 'weakest_label', 'message',
        'message_full', 'message_plain', 'components')
token = {i: hashlib.sha256(f'dks-rating-2026:{i}'.encode()).hexdigest()[:12] for i in [x['id'] for x in J['items']] + list(ref.values())}
sysd = {x['id']: {**{k: x[k] for k in SYS}, 'message_full': x['message_plain']} for x in J['items']}
pub = dict(items=[{k: v for k, v in x.items() if k not in HIDE} for x in J['items']], repeats=J['repeats'], reference=ref,
           clip=token, sys=base64.b64encode(json.dumps(sysd).encode()).decode(),
           configs={k: dict(primary=a, secondary=b, comp=c) for k, (a, b, c) in CFG.items()})
J['reference'] = ref
json.dump(J, open(os.path.join(OUT, 'items.json'), 'w'), indent=1)
pkg = os.path.join(OUT, 'package', 'DKS_rating_study')
os.makedirs(os.path.join(pkg, 'clips'), exist_ok=True)
tpl = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'rating_form_template.html')).read()
version = hashlib.sha256(tpl.encode()).hexdigest()[:10] + '-' + time.strftime('%Y%m%d')
open(os.path.join(pkg, 'index.html'), 'w').write(tpl.replace('__DATA__', json.dumps(pub)).replace('__VERSION__', version))
shutil.rmtree(os.path.join(pkg, 'clips'))
os.makedirs(os.path.join(pkg, 'clips'))
for i, t in token.items():
    shutil.copy(os.path.join(OUT, 'clips', i + '.mp4'), os.path.join(pkg, 'clips', t + '.mp4'))
json.dump(token, open(os.path.join(OUT, 'clip_tokens_DO_NOT_SHARE.json'), 'w'), indent=1)
print('form version', version)
shutil.copy(os.path.join(OUT, 'RATER_INSTRUCTIONS.txt'), os.path.join(pkg, 'RATER_INSTRUCTIONS.txt'))
shutil.make_archive(os.path.join(OUT, 'DKS_rating_study'), 'zip', os.path.join(OUT, 'package'))
print('package written')
