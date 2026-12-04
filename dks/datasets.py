"""Loaders for KIMORE, UI-PRMD (Vicon) and REHAB24-6 mapped to canonical joints.

Each loader yields Trial records: canonical joint dict J (T, d), up vector, fps,
subject, exercise key, labels. Paths are passed in (DATA_ROOT env var by default).
"""
import os, glob, re
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore', module='openpyxl')

ROOT = os.environ.get('DKS_DATA', 'data')


@dataclass
class Trial:
    dataset: str
    subject: str
    exercise: str
    tid: str
    J: dict
    up: np.ndarray
    fps: float
    ok: np.ndarray = None           # valid-frame mask
    correct: int = None             # binary label (trial or repetition level)
    score: float = None             # clinical score (KIMORE TS)
    reps_gt: list = field(default_factory=list)   # [(start, end, correct)] in frames
    meta: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- KIMORE (Kinect v2)
# Kinect v2 joint order (25 joints x [x, y, z, tracking state]).
KV2 = dict(spine_base=0, spine_mid=1, neck=2, head=3, l_sh=4, l_el=5, l_wr=6, l_hand=7, r_sh=8, r_el=9,
           r_wr=10, r_hand=11, l_hip=12, l_kn=13, l_an=14, l_foot=15, r_hip=16, r_kn=17, r_an=18,
           r_foot=19, spine_sh=20)
KIMORE_EX = {1: 'k_arm_lift', 2: 'k_trunk_tilt', 3: 'k_trunk_rot', 4: 'k_pelvis_rot', 5: 'k_squat'}


def _read_kinect_csv(path):
    rows = [r for r in open(path).read().splitlines() if r.strip(',; \t')]
    A = np.array([[float(v) for v in r.strip().strip(',').split(',')[:100]] for r in rows])
    return A.reshape(len(A), 25, 4)


def load_kimore(root=None):
    root = root or os.path.join(ROOT, 'kimore')
    out = {}
    for pos in sorted(glob.glob(os.path.join(root, '**', 'JointPosition*.csv'), recursive=True)):
        parts = pos.split(os.sep)
        ex_dir = parts[-3]                      # Es1..Es5
        if parts[-2] != 'Raw' or not re.fullmatch(r'Es[1-5]', ex_dir):
            continue
        subj = parts[-4]
        group = parts[-5]                       # Expert / NotExpert / BackPain / Parkinson / Stroke
        ex = int(ex_dir[2:])
        lab = glob.glob(os.path.join(os.sep.join(parts[:-2]), 'Label', f'ClinicalAssessment_{subj}.xlsx'))  # subject's own file only (E_ID3 Es3-Es5 also hold E_ID1's file); none -> TS missing
        ts = None
        if lab:
            df = pd.read_excel(lab[0])
            col = [c for c in df.columns if c.strip().lower() == f'clinical ts ex#{ex}']
            if col:
                ts = float(df[col[0]].iloc[0])
        try:
            A = _read_kinect_csv(pos)
        except Exception:
            continue
        if len(A) < 30:
            continue
        tsf = glob.glob(os.path.join(os.path.dirname(pos), 'TimeStamp*.csv'))
        fps = 30.0
        J = {k: A[:, i, :3] for k, i in KV2.items()}
        ok = (A[:, list(KV2.values()), 3] > 0).all(1) & np.isfinite(A[:, :, :3]).all((1, 2))
        if (subj, ex) in out and len(out[(subj, ex)].ok) >= len(A):
            continue                            # sessions with several JointPosition recordings: keep only the longest (most frames)
        out[(subj, ex)] = Trial('KIMORE', subj, KIMORE_EX[ex], f'{subj}_Es{ex}', J, np.array([0, 1.0, 0]), fps, ok,
                                score=ts, meta=dict(group=group, file=os.path.basename(pos)))
    return list(out.values())               # dict keeps the sorted-path order of the original loader


# ----------------------------------------------------------------------------- UI-PRMD (Vicon Plug-in Gait markers)
PIG = ['LFHD', 'RFHD', 'LBHD', 'RBHD', 'C7', 'T10', 'CLAV', 'STRN', 'RBAK', 'LSHO', 'LUPA', 'LELB', 'LFRM',
       'LWRA', 'LWRB', 'LFIN', 'RSHO', 'RUPA', 'RELB', 'RFRM', 'RWRA', 'RWRB', 'RFIN', 'LASI', 'RASI', 'LPSI',
       'RPSI', 'LTHI', 'LKNE', 'LTIB', 'LANK', 'LHEE', 'LTOE', 'RTHI', 'RKNE', 'RTIB', 'RANK', 'RHEE', 'RTOE']
UIPRMD_EX = {1: 'u_deep_squat', 2: 'u_hurdle_step', 3: 'u_inline_lunge', 4: 'u_side_lunge', 5: 'u_sit_to_stand',
             6: 'u_aslr', 7: 'u_sh_abduction', 8: 'u_sh_extension', 9: 'u_sh_rotation', 10: 'u_sh_scaption'}


def _harrington_hjc(M):
    """Hip joint centres from pelvis markers (Harrington et al. 2007 regression), z up, mm."""
    lasi, rasi, lpsi, rpsi = M['LASI'], M['RASI'], M['LPSI'], M['RPSI']
    o = (lasi + rasi) / 2
    y = rasi - lasi; y /= np.linalg.norm(y, axis=1, keepdims=True)           # to the right
    sacr = (lpsi + rpsi) / 2
    x = o - sacr; x -= np.sum(x * y, 1, keepdims=True) * y; x /= np.linalg.norm(x, axis=1, keepdims=True)  # anterior
    z = np.cross(x, y)                                                          # (x, y=right) -> z = down? fix below
    if np.nanmedian(z[:, 2]) < 0:                                               # NaN-safe medians: missing (zero) markers are NaN
        z = -z                                                                  # make z point up
    PW = np.nanmedian(np.linalg.norm(lasi - rasi, axis=1))
    PD = np.nanmedian(np.linalg.norm(o - sacr, axis=1))
    ax, az, lat = -0.24 * PD - 9.9, -0.30 * PW - 10.9, 0.33 * PW + 7.3
    r = o + ax * x + az * z + lat * y
    l = o + ax * x + az * z - lat * y
    return l, r


def _vicon_J(V):
    M = {n: V[:, i] for i, n in enumerate(PIG)}
    lh, rh = _harrington_hjc(M)
    return dict(l_sh=M['LSHO'], r_sh=M['RSHO'], l_el=M['LELB'], r_el=M['RELB'],
                l_wr=(M['LWRA'] + M['LWRB']) / 2, r_wr=(M['RWRA'] + M['RWRB']) / 2,
                l_hip=lh, r_hip=rh, l_kn=M['LKNE'], r_kn=M['RKNE'], l_an=M['LANK'], r_an=M['RANK'],
                l_hand=M['LFIN'], r_hand=M['RFIN'], c7=M['C7'], clav=M['CLAV'])


def load_uiprmd(segmented=True, root=None, seg_root=None):
    """segmented=True: one Trial per repetition (episode), label correct/incorrect.
    segmented=False: one Trial per 10-repetition recording (for counting)."""
    if segmented:
        seg_root = seg_root or os.environ.get('DKS_UIPRMD_SEG', os.path.join(os.path.dirname(ROOT), 'uiprmd'))
        dirs = [(os.path.join(seg_root, 'seg', 'Segmented Movements', 'Vicon', 'Positions'), 1),
                (os.path.join(seg_root, 'incseg', 'Incorrect Segmented Movements', 'Vicon', 'Positions'), 0)]
    else:
        root = root or os.path.join(ROOT, 'uiprmd')
        dirs = [(os.path.join(root, 'Movements', 'Vicon', 'Positions'), 1),
                (os.path.join(root, 'Incorrect Movements', 'Vicon', 'Positions'), 0)]
    out = []
    for d, corr in dirs:
        for f in sorted(glob.glob(os.path.join(d, '*.txt'))):
            m = re.match(r'm(\d+)_s(\d+)(?:_e(\d+))?_positions', os.path.basename(f))
            if not m:
                continue
            try:
                V = np.loadtxt(f, delimiter=',')
            except ValueError:
                V = np.loadtxt(f)
            if V.ndim != 2 or V.shape[1] != 117 or len(V) < 20:
                continue
            V = V.reshape(len(V), 39, 3)
            V[np.all(V == 0, axis=2)] = np.nan  # Vicon writes missing markers as (0, 0, 0)
            ex, s, e = int(m.group(1)), m.group(2), m.group(3)
            tid = os.path.basename(f).replace('_positions', '').replace('.txt', '')
            with np.errstate(invalid='ignore', divide='ignore'):
                J = _vicon_J(V)
            ok = np.all([np.isfinite(v).all(1) for v in J.values()], 0)
            if ok.mean() < 0.8:
                continue
            t = Trial('UI-PRMD', f's{s}', UIPRMD_EX[ex], tid, J, np.array([0, 0, 1.0]), 100.0, ok,
                      correct=corr, meta=dict(episode=e))
            if not segmented:
                t.reps_gt = [(None, None, corr)] * 10
            out.append(t)
    return out


# ----------------------------------------------------------------------------- REHAB24-6 (mocap joints + camera projections)
R24 = ['Hips', 'Spine', 'Spine1', 'Neck', 'Head', 'Head_end', 'LeftShoulder', 'LeftArm', 'LeftForeArm', 'LeftHand',
       'LeftHand_end', 'RightShoulder', 'RightArm', 'RightForeArm', 'RightHand', 'RightHand_end', 'LeftUpLeg',
       'LeftLeg', 'LeftFoot', 'LeftToeBase', 'LeftToeBase_end', 'RightUpLeg', 'RightLeg', 'RightFoot',
       'RightToeBase', 'RightToeBase_end']
R24_MAP = dict(l_sh='LeftArm', r_sh='RightArm', l_el='LeftForeArm', r_el='RightForeArm', l_wr='LeftHand',
               r_wr='RightHand', l_hip='LeftUpLeg', r_hip='RightUpLeg', l_kn='LeftLeg', r_kn='RightLeg',
               l_an='LeftFoot', r_an='RightFoot')
REHAB_EX = {1: 'r_arm_abduction', 2: 'r_arm_vw', 3: 'r_pushup', 4: 'r_leg_abduction', 5: 'r_lunge', 6: 'r_squat'}


def _r24_J(X):
    return {k: X[:, R24.index(v)] for k, v in R24_MAP.items()}


def load_rehab(source='3d', root=None):
    """source: '3d' (mocap joints, y up, m), 'c17' / 'c18' (mocap joints projected to the camera, pixels).
    One Trial per video; reps_gt holds annotated repetitions with correctness."""
    root = root or os.path.join(ROOT, 'rehab')
    seg = pd.read_csv(os.path.join(root, 'Segmentation.csv'), sep=';')
    out = []
    for vid, g in seg.groupby('video_id'):
        ex = int(g.exercise_id.iloc[0])
        f = (os.path.join(root, '3d_joints', f'Ex{ex}', f'{vid}-30fps.npy') if source == '3d'
             else os.path.join(root, '2d_joints', f'Ex{ex}', f'{vid}-{source}-30fps.npy'))
        if not os.path.exists(f):
            continue
        X = np.load(f)
        X = X[..., :3] if source == '3d' else X
        up = np.array([0, 1.0, 0]) if source == '3d' else np.array([0, -1.0])
        ok = np.isfinite(X).all((1, 2))
        reps = [(int(r.first_frame), int(r.last_frame), int(r.correctness)) for r in g.itertuples()]
        out.append(Trial('REHAB24-6', f'p{int(g.person_id.iloc[0])}', REHAB_EX[ex], vid, _r24_J(X), up, 30.0, ok,
                         reps_gt=reps,
                         meta=dict(orient=g.cam17_orientation.iloc[0], subtype=list(g.exercise_subtype.fillna('').unique()),
                                   rep_subtype=list(g.exercise_subtype.fillna('')),
                                   mocap_err=list(g.mocap_erroneous))))
    return out
