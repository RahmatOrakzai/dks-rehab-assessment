"""REHAB24-6 trials from MediaPipe Pose run on the RGB videos (2D image keypoints, pixels)."""
import os
import numpy as np
import pandas as pd
from .datasets import Trial, REHAB_EX, ROOT

MPI = dict(l_sh=11, r_sh=12, l_el=13, r_el=14, l_wr=15, r_wr=16, l_hip=23, r_hip=24, l_kn=25, r_kn=26,
           l_an=27, r_an=28)


def load_rehab_mp(cam='c17', root=None, mp_dir=None):
    root = root or os.path.join(ROOT, 'rehab')
    mp_dir = mp_dir or os.path.join(root, 'mp')
    seg = pd.read_csv(os.path.join(root, 'Segmentation.csv'), sep=';')
    camname = {'c17': 'Camera17-30fps', 'c18': 'Camera18-30fps-transposed'}[cam]
    out = []
    for vid, g in seg.groupby('video_id'):
        ex = int(g.exercise_id.iloc[0])
        f = os.path.join(mp_dir, f'Ex{ex}', f'{vid}-{camname}.npz')
        if not os.path.exists(f):
            continue
        z = np.load(f)
        X = z['img'].astype(float)                     # (T, 33, 3): x, y, visibility
        J = {k: X[:, i, :2] for k, i in MPI.items()}
        ok = np.isfinite(X[:, list(MPI.values()), :2]).all((1, 2))
        if ok.mean() < 0.5:
            continue
        reps = [(int(r.first_frame), int(r.last_frame), int(r.correctness)) for r in g.itertuples()]
        out.append(Trial('REHAB24-6', f'p{int(g.person_id.iloc[0])}', REHAB_EX[ex], vid, J, np.array([0, -1.0]),
                         float(z['fps']), ok, reps_gt=reps,
                         meta=dict(orient=g.cam17_orientation.iloc[0], ms=float(np.mean(z['ms'])),
                                   vis=X[:, list(MPI.values()), 2])))
    return out
