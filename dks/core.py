"""Decomposed Kinematic Similarity (DKS): interpretable, training-free exercise scoring.

Pipeline: 2D/3D keypoints -> unsigned anatomical joint angles -> filtered angle curves ->
adaptive repetition segmentation -> per-repetition components (shape, amplitude,
end-range, tempo, smoothness, compensation) scored against a reference distribution.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.signal import butter, filtfilt, find_peaks
from dtaidistance import dtw

# MediaPipe indices
MP = dict(nose=0, l_sh=11, r_sh=12, l_el=13, r_el=14, l_wr=15, r_wr=16,
          l_hip=23, r_hip=24, l_kn=25, r_kn=26, l_an=27, r_an=28)


# ----------------------------------------------------------------------------- kinematics
def joint_angle(a, b, c):
    """Unsigned angle ABC in degrees (0-180) for arrays of shape (T, d)."""
    ba, bc = a - b, c - b
    cos = np.sum(ba * bc, -1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def segment_vertical_angle(top, bottom):
    """Angle (deg) of segment bottom->top from image vertical; image y points down."""
    v = top - bottom
    return np.degrees(np.arctan2(np.abs(v[:, 0]), -v[:, 1]))


def fill_and_filter(x, vis=None, fps=25.0, cutoff=4.0, vis_thr=0.5):
    """Linear gap-fill of low-visibility samples then zero-phase 4th-order Butterworth."""
    x = np.asarray(x, float).copy()
    if vis is not None:
        bad = vis < vis_thr
        if bad.all():
            return x
        if bad.any():
            idx = np.arange(len(x))
            x[bad] = np.interp(idx[bad], idx[~bad], x[~bad])
    wn = min(cutoff / (fps / 2), 0.99)
    b, a = butter(4, wn)
    return filtfilt(b, a, x) if len(x) > 15 else x


# Exercise definitions: primary angle (drives repetitions), secondary angles (quality),
# compensation angles (should stay near reference). Each angle is (fn, keypoints...).
def _side_angles(P, s):
    sh, el, wr, hip, kn, an = (P[:, MP[f'{s}_{k}']] for k in ['sh', 'el', 'wr', 'hip', 'kn', 'an'])
    return {
        'knee_flex': 180 - joint_angle(hip, kn, an),
        'hip_flex': 180 - joint_angle(sh, hip, kn),
        'shoulder_elev': joint_angle(el, sh, hip),
        'elbow_flex': 180 - joint_angle(sh, el, wr),
    }


EXERCISES = {
    'squat': dict(primary='knee_flex', secondary=['hip_flex'], comp=['trunk_lean']),
    'shoulder_abduction': dict(primary='shoulder_elev', secondary=['elbow_flex'], comp=['trunk_lean']),
    'straight_leg_raise': dict(primary='hip_flex', secondary=['knee_flex'], comp=['contra_hip_flex']),
    'swiss_ball': dict(primary='knee_flex', secondary=['hip_flex'], comp=['trunk_lean']),
}


def compute_angles(P, vis, fps, exercise):
    """P: (T, 33, 2) pixel coords. Returns dict of filtered angle curves for the more active side."""
    cfg = EXERCISES[exercise]
    sides = {s: _side_angles(P, s) for s in ('l', 'r')}
    rom = {s: np.ptp(sides[s][cfg['primary']]) for s in sides}
    s = max(rom, key=rom.get)
    o = 'l' if s == 'r' else 'r'
    out = dict(sides[s])
    out['contra_hip_flex'] = sides[o]['hip_flex']
    mid_sh = (P[:, MP['l_sh']] + P[:, MP['r_sh']]) / 2
    mid_hip = (P[:, MP['l_hip']] + P[:, MP['r_hip']]) / 2
    out['trunk_lean'] = segment_vertical_angle(mid_sh, mid_hip)
    v = vis[:, [MP[f'{s}_sh'], MP[f'{s}_el'], MP[f'{s}_hip'], MP[f'{s}_kn']]].min(1) if vis is not None else None
    return {k: fill_and_filter(a, v, fps) for k, a in out.items()}, s


# ----------------------------------------------------------------------------- repetitions
def segment_reps(theta, fps, ref_rom=None, ref_period_s=None, rel_prom=0.35):
    """Repetitions as trough->peak->trough windows on the primary angle.
    Prominence adapts to the reference ROM (or the clip's own ROM if no reference)."""
    rom = ref_rom if ref_rom is not None else np.ptp(theta)
    prom = max(rel_prom * rom, 5.0)
    dist = int(0.4 * ref_period_s * fps) if ref_period_s else int(0.6 * fps)
    peaks, _ = find_peaks(theta, prominence=prom, distance=max(dist, 1))
    reps = []
    for p in peaks:
        left = theta[:p]
        right = theta[p:]
        # start = last point before the peak where the angle is within 20 % of the local minimum
        lo_l = left.min() if len(left) else theta[p]
        lo_r = right.min()
        thr_l = lo_l + 0.2 * (theta[p] - lo_l)
        thr_r = lo_r + 0.2 * (theta[p] - lo_r)
        s_idx = np.where(left <= thr_l)[0]
        e_idx = np.where(right <= thr_r)[0]
        s = s_idx[-1] if len(s_idx) else 0
        e = p + (e_idx[0] if len(e_idx) else len(right) - 1)
        if e - s > 0.3 * fps:
            reps.append((s, p, e))
    # remove overlaps (keep order)
    clean = []
    for r in reps:
        if clean and r[0] < clean[-1][2]:
            r = (clean[-1][2], r[1], r[2])
        clean.append(r)
    return clean


# ----------------------------------------------------------------------------- reference
def resample(x, n=100):
    return np.interp(np.linspace(0, len(x) - 1, n), np.arange(len(x)), x)


@dataclass
class Reference:
    exercise: str
    template: dict = field(default_factory=dict)   # angle -> mean curve (100 samples)
    band: dict = field(default_factory=dict)       # angle -> per-sample SD
    rom: dict = field(default_factory=dict)        # angle -> (mean, sd)
    peak: dict = field(default_factory=dict)
    trough: dict = field(default_factory=dict)
    dur: tuple = (1.0, 0.2)
    sparc: tuple = (-3.0, 0.5)
    shape_d: dict = field(default_factory=dict)    # angle -> (mean, sd) of within-reference DTW distances


def sparc(v, fps, fc=10.0, amp_th=0.05, pad=4):
    """Spectral arc length smoothness (Balasubramanian et al.). More negative = less smooth."""
    n = int(2 ** np.ceil(np.log2(len(v)) + pad))
    f = np.arange(n) * fps / n
    M = np.abs(np.fft.fft(v, n))
    M = M / (M.max() + 1e-12)
    sel = f <= fc
    f, M = f[sel], M[sel]
    idx = np.where(M >= amp_th)[0]
    if len(idx) < 2:
        return 0.0
    f, M = f[: idx[-1] + 1], M[: idx[-1] + 1]
    df, dM = np.diff(f) / (f[-1] - f[0] + 1e-12), np.diff(M)
    return -float(np.sum(np.sqrt(df ** 2 + dM ** 2)))


def rep_features(angles, rep, fps, keys):
    s, p, e = rep
    feats = {}
    for k in keys:
        seg = angles[k][s:e + 1]
        feats[k] = dict(curve=seg, rom=np.ptp(seg), peak=seg.max(), trough=seg.min())
    prim = angles[keys[0]][s:e + 1]
    feats['_dur'] = (e - s) / fps
    feats['_sparc'] = sparc(np.gradient(prim) * fps, fps)
    return feats


def znorm(x):
    return (x - x.mean()) / (x.std() + 1e-9)


def shape_dist(a, b):
    """DTW distance between z-normalised, resampled curves, window 20 %."""
    a, b = znorm(resample(a)), znorm(resample(b))
    return dtw.distance_fast(a.astype(np.double), b.astype(np.double), window=20, use_pruning=False)


def build_reference(rep_feats, exercise, keys):
    """rep_feats: list of rep_features dicts from reference (training) repetitions."""
    R = Reference(exercise)
    for k in keys:
        curves = np.stack([resample(f[k]['curve']) for f in rep_feats])
        R.template[k] = curves.mean(0)
        R.band[k] = curves.std(0) + 1e-6
        for name, store in (('rom', R.rom), ('peak', R.peak), ('trough', R.trough)):
            vals = np.array([f[k][name] for f in rep_feats])
            store[k] = (vals.mean(), max(vals.std(), 3.0))   # floor: 3 deg measurement noise
        d = [shape_dist(f[k]['curve'], R.template[k]) for f in rep_feats]
        R.shape_d[k] = (np.mean(d), max(np.std(d), 0.25))
    durs = np.array([f['_dur'] for f in rep_feats])
    R.dur = (durs.mean(), max(durs.std(), 0.15 * durs.mean()))
    sp = np.array([f['_sparc'] for f in rep_feats])
    R.sparc = (sp.mean(), max(sp.std(), 0.2))
    return R


# ----------------------------------------------------------------------------- scoring
def _to_unit(z, tol=2.0):
    """Map a non-negative deviation (in reference SDs) to (0,1]; 1 = within tolerance."""
    z = max(z, 0.0)
    return float(1.0 / (1.0 + np.exp(2.0 * (z - tol))) / (1.0 / (1.0 + np.exp(-2.0 * tol))))


def score_rep(f, R, cfg):
    prim, sec, comp = cfg['primary'], cfg['secondary'], cfg['comp']
    c = {}
    # amplitude: one-sided — only penalise doing LESS range than reference
    m, sd = R.rom[prim]
    c['amplitude'] = _to_unit((m - f[prim]['rom']) / sd)
    # end-range: peak shortfall on primary (two-sided for trough/start position)
    c['end_range'] = min(_to_unit((R.peak[prim][0] - f[prim]['peak']) / R.peak[prim][1]),
                         _to_unit(abs(f[prim]['trough'] - R.trough[prim][0]) / R.trough[prim][1]))
    # shape: DTW distance of z-normalised curves vs reference template
    m, sd = R.shape_d[prim]
    c['shape'] = _to_unit((shape_dist(f[prim]['curve'], R.template[prim]) - m) / sd)
    # tempo: two-sided duration deviation
    c['tempo'] = _to_unit(abs(f['_dur'] - R.dur[0]) / R.dur[1])
    # smoothness: one-sided (less smooth than reference)
    c['smoothness'] = _to_unit((R.sparc[0] - f['_sparc']) / R.sparc[1])
    # secondary-joint pattern: deviation of the secondary joints' ROM/peak (two-sided)
    sec_scores = [_to_unit(abs(f[k]['peak'] - R.peak[k][0]) / R.peak[k][1]) for k in sec]
    c['secondary'] = float(np.min(sec_scores)) if sec_scores else 1.0
    # compensation: non-target joints should stay within reference envelope (one-sided: more motion is bad)
    comp_scores = [_to_unit((f[k]['peak'] - R.peak[k][0]) / R.peak[k][1]) for k in comp]
    c['compensation'] = float(np.min(comp_scores)) if comp_scores else 1.0
    return c


def aggregate(components, weights=None):
    keys = list(components)
    w = np.ones(len(keys)) if weights is None else np.array([weights.get(k, 0) for k in keys])
    v = np.clip(np.array([components[k] for k in keys]), 1e-3, 1)
    return float(np.exp(np.sum(w * np.log(v)) / w.sum()))


FEEDBACK = {
    'amplitude': 'range of motion smaller than target',
    'end_range': 'end position does not reach target angle',
    'shape': 'movement pattern differs from reference',
    'tempo': 'speed differs from reference',
    'smoothness': 'movement is jerky',
    'secondary': 'supporting joint ({joint}) position differs',
    'compensation': 'compensatory movement ({joint})',
}


def feedback(components, cfg, side):
    worst = min(components, key=components.get)
    if components[worst] > 0.7:
        return 'Good repetition'
    joint = cfg['secondary'][0] if worst == 'secondary' else (cfg['comp'][0] if worst == 'compensation' else cfg['primary'])
    return f"{'Left' if side == 'l' else 'Right'} {cfg['primary'].replace('_', ' ')}: " + FEEDBACK[worst].format(joint=joint.replace('_', ' '))
