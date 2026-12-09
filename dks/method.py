"""DKS: repetition segmentation, features, robust reference distribution and component scores.

Conventions: the primary angle is multiplied by the exercise polarity so that a larger
value always means "further into the movement". Reference statistics are robust
(median, 1.4826*MAD) with measurement-noise floors.
"""
from dataclasses import dataclass, field
import numpy as np
from scipy.signal import find_peaks
from dtaidistance import dtw
from .core import sparc, resample, znorm, aggregate
from .kin import exercise_angles

ANGLE_FLOOR, DUR_FLOOR, SHAPE_FLOOR, SPARC_FLOOR = 3.0, 0.10, 0.25, 0.2
COMPONENTS = ['amplitude', 'end_range', 'shape', 'tempo', 'smoothness', 'secondary', 'compensation']


def keys_of(cfg):
    return [cfg['primary']] + list(cfg['secondary']) + list(cfg['comp'])


SIDE_RULE = 'robust'     # working side: larger 2nd-98th percentile range of the primary angle
LIMB = {'knee_flex', 'hip_flex', 'shoulder_elev', 'elbow_flex', 'forearm_yaw', 'forearm_vert'}


def angles_for(trial, cfg, side=None, J=None):
    """Filtered angle curves; primary multiplied by polarity.
    Side rule (unilateral exercises, side not prescribed): the side whose primary angle has the larger
    robust range (2nd-98th percentile), so brief non-exercise movements do not decide the side."""
    J = J if J is not None else trial.J
    if side is None and SIDE_RULE in ('robust', 'excursion') and cfg.get('side') != 'b' and cfg['primary'] in LIMB:
        best = None
        for s in ('l', 'r'):
            A, _ = exercise_angles(J, trial.up, trial.fps, cfg, trial.ok, side=s)
            th = cfg['pol'] * A[cfg['primary']]
            exc = (np.percentile(th, 98) - np.percentile(th, 2) if SIDE_RULE == 'robust'
                   else sum(np.ptp(th[a:b + 1]) for a, _, b in segment_reps(th, trial.fps)))
            if best is None or exc > best[0]:
                best = (exc, A, s)
        _, A, side = best
    else:
        A, side = exercise_angles(J, trial.up, trial.fps, cfg, trial.ok, side=side)
    A[cfg['primary']] = cfg['pol'] * A[cfg['primary']]
    return A, side


# ----------------------------------------------------------------------------- repetitions
def segment_reps(theta, fps, ref_rom=None, ref_period_s=None, rel_prom=0.35, min_prom=5.0):
    """Trough-peak-trough repetitions on the primary angle. Prominence adapts to the
    reference ROM (or the clip's own robust ROM when no reference is given)."""
    if ref_rom is None:
        ref_rom = np.percentile(theta, 98) - np.percentile(theta, 2)
    prom = max(rel_prom * ref_rom, min_prom)
    dist = int(0.4 * ref_period_s * fps) if ref_period_s else int(0.6 * fps)
    peaks, _ = find_peaks(theta, prominence=prom, distance=max(dist, 1))
    reps = []
    bounds = np.r_[0, peaks, len(theta) - 1]
    for i, p in enumerate(peaks):
        lo, hi = bounds[i], bounds[i + 2]          # previous and next peak (or clip ends)
        left, right = theta[lo:p + 1], theta[p:hi + 1]
        lo_l, lo_r = left.min(), right.min()        # local troughs on each side
        thr_l = lo_l + 0.2 * (theta[p] - lo_l)
        thr_r = lo_r + 0.2 * (theta[p] - lo_r)
        s_idx = np.where(left <= thr_l)[0]
        e_idx = np.where(right <= thr_r)[0]
        s = lo + (s_idx[-1] if len(s_idx) else 0)
        e = p + (e_idx[0] if len(e_idx) else len(right) - 1)
        if e - s > 0.3 * fps:
            reps.append((int(s), int(p), int(e)))
    clean = []
    for r in reps:
        if clean and r[0] < clean[-1][2]:
            r = (clean[-1][2], r[1], r[2])
        if r[0] < r[1] < r[2]:
            clean.append(r)
    return clean


# ----------------------------------------------------------------------------- features
def rep_features(A, s, e, fps, cfg):
    f = {}
    for k in keys_of(cfg):
        seg = np.asarray(A[k][s:e + 1], float)
        f[k] = dict(curve=seg, rom=float(np.ptp(seg)), peak=float(seg.max()), trough=float(seg.min()),
                    absmax=float(np.abs(seg).max()))
    prim = f[cfg['primary']]['curve']
    f['_dur'] = (e - s) / fps
    f['_sparc'] = sparc(np.gradient(prim) * fps, fps) if len(prim) > 4 else 0.0
    return f


def shape_dist(a, b):
    a, b = znorm(resample(a)), znorm(resample(b))
    return dtw.distance_fast(a.astype(np.double), b.astype(np.double), window=20, use_pruning=False)


def _robust(v, floor):
    v = np.asarray(v, float)
    med = float(np.median(v))
    sd = 1.4826 * float(np.median(np.abs(v - med)))
    return med, max(sd, floor)


@dataclass
class Reference:
    cfg: dict
    template: dict = field(default_factory=dict)
    rom: dict = field(default_factory=dict)
    peak: dict = field(default_factory=dict)
    trough: dict = field(default_factory=dict)
    absmax: dict = field(default_factory=dict)
    shape_d: tuple = (0.0, 1.0)
    logdur: tuple = (0.0, 0.2)
    sparc: tuple = (-3.0, 0.5)
    n: int = 0

    @property
    def period(self):
        return float(np.exp(self.logdur[0]))


def build_reference(feats, cfg, template='mean'):
    """feats: rep_features of reference (correct, training-subject) repetitions."""
    R = Reference(cfg, n=len(feats))
    for k in keys_of(cfg):
        curves = np.stack([resample(f[k]['curve']) for f in feats])
        if template == 'dba' and k == cfg['primary'] and len(feats) > 2 and np.isfinite(curves).all():
            from tslearn.barycenters import dtw_barycenter_averaging
            R.template[k] = dtw_barycenter_averaging(curves[:, :, None], max_iter=10)[:, 0]
        else:
            R.template[k] = np.median(curves, 0)
        for name, store in (('rom', R.rom), ('peak', R.peak), ('trough', R.trough), ('absmax', R.absmax)):
            store[k] = _robust([f[k][name] for f in feats], ANGLE_FLOOR)
    p = cfg['primary']
    R.shape_d = _robust([shape_dist(f[p]['curve'], R.template[p]) for f in feats], SHAPE_FLOOR)
    R.logdur = _robust(np.log([max(f['_dur'], 1e-3) for f in feats]), DUR_FLOOR)
    R.sparc = _robust([f['_sparc'] for f in feats], SPARC_FLOOR)
    return R


# ----------------------------------------------------------------------------- scoring
def to_unit(z, tol=2.0):
    """Non-negative deviation in reference SDs -> (0, 1]; ~1 inside the tolerance, 0.5 at z = tol."""
    z = max(float(z), 0.0)
    return float((1.0 / (1.0 + np.exp(2.0 * (z - tol)))) * (1.0 + np.exp(-2.0 * tol)))


def deviations(f, R):
    """Signed/one-sided deviations in reference SDs (the raw, unbounded component inputs)."""
    cfg = R.cfg
    p = cfg['primary']
    d = {}
    d['amplitude'] = (R.rom[p][0] - f[p]['rom']) / R.rom[p][1]
    d['end_range'] = max((R.peak[p][0] - f[p]['peak']) / R.peak[p][1],
                         abs(f[p]['trough'] - R.trough[p][0]) / R.trough[p][1])
    d['shape'] = (shape_dist(f[p]['curve'], R.template[p]) - R.shape_d[0]) / R.shape_d[1]
    d['tempo'] = abs(np.log(max(f['_dur'], 1e-3)) - R.logdur[0]) / R.logdur[1]
    d['smoothness'] = (R.sparc[0] - f['_sparc']) / R.sparc[1]
    d['secondary'] = max([max(abs(f[k]['peak'] - R.peak[k][0]) / R.peak[k][1],
                              abs(f[k]['trough'] - R.trough[k][0]) / R.trough[k][1]) for k in cfg['secondary']] or [0])
    d['compensation'] = max([(f[k]['absmax'] - R.absmax[k][0]) / R.absmax[k][1] for k in cfg['comp']] or [0])
    return d


def score_rep(f, R, tol=2.0):
    return {k: to_unit(v, tol) for k, v in deviations(f, R).items()}


def overall(components, weights=None, drop=()):
    c = {k: v for k, v in components.items() if k not in drop}
    return aggregate(c, weights)


FEEDBACK = {
    'amplitude': 'range of motion is smaller than the target',
    'end_range': 'the end position does not reach the target angle',
    'shape': 'the movement pattern differs from the reference',
    'tempo': 'the speed differs from the reference',
    'smoothness': 'the movement is jerky',
    'secondary': 'the {joint} position differs from the reference',
    'compensation': 'compensatory movement at the {joint}',
    'posture': 'the {joint} differs from the reference posture',
}


def feedback(components, cfg, side, thr=0.7, posture_joint=None):
    worst = min(components, key=components.get)
    if components[worst] > thr:
        return 'Good repetition'
    joint = {'secondary': cfg['secondary'][0], 'compensation': cfg['comp'][0],
             'posture': (posture_joint or 'body').replace('ipsi_', 'same-side ').replace('contra_', 'other-side ')}.get(worst, cfg['primary'])
    who = {'l': 'Left ', 'r': 'Right ', 'b': ''}.get(side, '')
    return f"{who}{cfg['primary'].replace('_', ' ')}: " + FEEDBACK[worst].format(joint=joint.replace('_', ' '))
