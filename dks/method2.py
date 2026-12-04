"""DKS v2 candidates (development on UI-PRMD only; frozen before the held-out runs).

Additions over v1.1, each aimed at a failure mode seen in v1:
  * curve-based secondary deviation: whole secondary-angle curves are compared with the reference
    template, not only their peak and trough;
  * a 'posture' component: every anatomical angle the configuration does not name is compared with
    the reference, so errors at joints the clinician did not configure (e.g. the trunk in a lunge) are
    still seen; the feedback names the joint;
  * local references: robust statistics from the k reference repetitions closest to the test
    repetition on the primary angle, which absorbs between-person differences in correct technique;
  * aggregation variants (tempo and smoothness reported but not aggregated).
"""
import numpy as np
from dtaidistance import dtw
from .core import resample
from .kin import all_angles, lowpass, fill_gaps
from . import method as M

L = 50                      # samples per resampled curve
CURVE_FLOOR = 3.0           # degrees RMS
LIMB = ('knee_flex', 'hip_flex', 'shoulder_elev', 'elbow_flex', 'forearm_yaw', 'forearm_vert')
SIGNED_LAT = ('trunk_tilt', 'trunk_rot', 'pelvis_yaw', 'shoulder_yaw')


def trial_angles(trial, cutoff=4.0):
    A = all_angles(trial.J, trial.up)
    return {k: lowpass(fill_gaps(v, trial.ok), trial.fps, cutoff) for k, v in A.items()}


def body_curves(TA, s, e, side):
    """All anatomical angles for one repetition, named relative to the working side
    (ipsi_/contra_) so that left- and right-sided repetitions are comparable."""
    o = {'l': 'r', 'r': 'l'}.get(side, 'r')
    sd = side if side in ('l', 'r') else 'l'
    sign = -1.0 if side == 'r' else 1.0
    out = {}
    for k, v in TA.items():
        seg = np.asarray(v[s:e + 1], float)
        if not np.isfinite(seg).all() or len(seg) < 3:
            continue
        if k[:2] in ('l_', 'r_') and k[2:] in LIMB:
            name = ('ipsi_' if k[0] == sd else 'contra_') + k[2:]
        elif k in SIGNED_LAT:
            name, seg = k, sign * seg
        else:
            name = k
        out[name] = resample(seg, L)
    return out


def config_names(cfg):
    """Names (ipsi_/contra_ convention) of the angles the configuration already uses."""
    used = set()
    for k in M.keys_of(cfg):
        if k.startswith('contra_'):
            used.add(k)
        elif k in LIMB:
            used |= {'ipsi_' + k} | ({'contra_' + k} if cfg.get('side') == 'b' else set())
        else:
            used.add(k)
    return used


def _d(a, b):
    return dtw.distance_fast(np.ascontiguousarray(a, dtype=np.double), np.ascontiguousarray(b, dtype=np.double),
                             window=5, use_pruning=False) / np.sqrt(L)


def _top(z, n):
    v = sorted(z.values(), reverse=True)[:n]
    return float(np.mean(v)) if v else 0.0


POOL = {'max': lambda z: _top(z, 1), 'top3': lambda z: _top(z, 3),
        'mean': lambda z: float(np.mean(list(z.values()))) if z else 0.0}


UPPER = ('shoulder_elev', 'elbow_flex', 'forearm_yaw', 'forearm_vert')
LOWER = ('knee_flex', 'hip_flex')
TRUNK = ('trunk_lean', 'trunk_tilt', 'trunk_flex', 'trunk_rot', 'pelvis_yaw', 'shoulder_yaw')


def half_of(cfg):
    """Body half an exercise works in, from its primary angle (None: trunk exercise, whole body)."""
    p = cfg['primary'].replace('contra_', '')
    return 'upper' if p in UPPER else 'lower' if p in LOWER else None


def region_of(name):
    base = name.split('_', 1)[1] if name.startswith(('ipsi_', 'contra_')) else name
    return 'upper' if base in UPPER else 'lower' if base in LOWER else 'trunk'


def subsets(post, cfg):
    """Exploratory half-body variants of the posture component (all = frozen v2)."""
    h = half_of(cfg)
    if h is None:
        return {'all': post, 'half': post, 'halfonly': post, 'other': post}
    o = 'lower' if h == 'upper' else 'upper'
    return {'all': post,
            'half': [k for k in post if region_of(k) in (h, 'trunk')],
            'halfonly': [k for k in post if region_of(k) == h],
            'other': [k for k in post if region_of(k) in (o, 'trunk')]}


class Ref2:
    """Reference for the curve-based components (secondary curves and posture)."""

    def __init__(self, recs, cfg):
        self.cfg = cfg
        p = cfg['primary']
        self.sec = [k for k in cfg['secondary']]
        names = set.intersection(*[set(r['x']) for r in recs])
        self.post = sorted(names - config_names(cfg))
        self.tmpl, self.stat = {}, {}
        for k in self.post:
            C = np.stack([r['x'][k] for r in recs])
            self.tmpl[k] = np.median(C, 0)
            self.stat[k] = M._robust([_d(c, self.tmpl[k]) for c in C], CURVE_FLOOR)
        for k in self.sec:
            C = np.stack([resample(r['f'][k]['curve'], L) for r in recs])
            self.tmpl['sec:' + k] = np.median(C, 0)
            self.stat['sec:' + k] = M._robust([_d(c, self.tmpl['sec:' + k]) for c in C], CURVE_FLOOR)
        Zs = [self._post_zs(r) for r in recs]
        self.post_ref = {m: M._robust([POOL[m](z) for z in Zs], 0.5) for m in POOL}
        self.sub = subsets(self.post, cfg)
        self.sub_ref = {n: M._robust([self._sub_mean(z, ks) for z in Zs], 0.5) for n, ks in self.sub.items()}

    @staticmethod
    def _sub_mean(z, keys):
        v = [z[k] for k in keys if k in z]
        return float(np.mean(v)) if v else 0.0

    def _post_zs(self, r):
        return {k: (_d(r['x'][k], self.tmpl[k]) - self.stat[k][0]) / self.stat[k][1] for k in self.post if k in r['x']}

    def _post_z(self, r):
        zs = self._post_zs(r)
        if not zs:
            return 0.0, None
        joint = max(zs, key=zs.get)
        return zs[joint], joint

    def deviations(self, r):
        d = {}
        d['secondary_curve'] = max([(_d(resample(r['f'][k]['curve'], L), self.tmpl['sec:' + k])
                                     - self.stat['sec:' + k][0]) / self.stat['sec:' + k][1] for k in self.sec] or [0])
        zs = self._post_zs(r)
        joint = max(zs, key=zs.get) if zs else None
        for m, fn in POOL.items():
            d['posture' + ('' if m == 'max' else '_' + m)] = (fn(zs) - self.post_ref[m][0]) / self.post_ref[m][1]
        for n, ks in self.sub.items():
            if n != 'all':
                d['posture_' + n] = (self._sub_mean(zs, ks) - self.sub_ref[n][0]) / self.sub_ref[n][1]
        return d, joint


def local_pool(r, pool, cfg, k):
    """The k reference repetitions closest to r on the raw primary-angle curve."""
    p = cfg['primary']
    a = resample(r['f'][p]['curve'], L)
    dist = np.array([_d(a, resample(q['f'][p]['curve'], L)) for q in pool])
    return [pool[i] for i in np.argsort(dist)[:k]]


# ----------------------------------------------------------------------------- final DKS score (frozen)
SCORED = ('amplitude', 'end_range', 'shape', 'secondary', 'compensation', 'posture')
ALL_COMPONENTS = ('amplitude', 'end_range', 'shape', 'tempo', 'smoothness', 'secondary', 'compensation', 'posture')


def score_final(rec, R, R2):
    """Components of the final method and its overall score.
    rec: repetition record with 'f' (configured angles) and 'x' (all body angles); R: scalar reference
    (method.build_reference); R2: curve reference (Ref2). Returns (components, overall, posture joint)."""
    c = M.score_rep(rec['f'], R)
    d2, joint = R2.deviations(rec)
    c['secondary'] = min(c['secondary'], M.to_unit(d2['secondary_curve']))
    c['posture'] = M.to_unit(d2['posture_mean'])
    v = np.clip([c[k] for k in SCORED], 1e-3, 1)
    return c, float(np.exp(np.mean(np.log(v)))), joint


def add_body_curves(trial, recs):
    TA = trial_angles(trial)
    for r in recs:
        r['x'] = body_curves(TA, r['s'], r['e'], r['side'])
    return recs
