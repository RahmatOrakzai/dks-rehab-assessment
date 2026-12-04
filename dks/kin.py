"""Sensor-agnostic kinematics: canonical joints -> anatomical angle curves (degrees).

Every loader maps its skeleton to the same canonical joints
(l_/r_ sh, el, wr, hip, kn, an) and passes an `up` vector, so the same angle
definitions are used for Vicon, Kinect, mocap-3D and image-2D keypoints.
Angles are unsigned anatomical angles, except trunk tilt/rotation and pelvis yaw,
which are signed about an anatomical zero (upright / aligned).
"""
import numpy as np
from scipy.signal import butter, filtfilt

CANON = ['l_sh', 'r_sh', 'l_el', 'r_el', 'l_wr', 'r_wr', 'l_hip', 'r_hip', 'l_kn', 'r_kn', 'l_an', 'r_an']


def joint_angle(a, b, c):
    """Unsigned angle ABC in degrees for (T, d) arrays."""
    ba, bc = a - b, c - b
    cos = np.sum(ba * bc, -1) / (np.linalg.norm(ba, axis=-1) * np.linalg.norm(bc, axis=-1) + 1e-9)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def _horiz(v, up):
    return v - np.sum(v * up, -1, keepdims=True) * up


def _signed_horiz_angle(a, b, up):
    """Signed angle (deg) from a to b after projecting both onto the horizontal plane."""
    a, b = _unit(_horiz(a, up)), _unit(_horiz(b, up))
    s = np.sum(np.cross(a, b) * up, -1)
    c = np.sum(a * b, -1)
    return np.degrees(np.arctan2(s, c))


def lowpass(x, fps, cutoff=4.0, order=4):
    x = np.asarray(x, float)
    wn = min(cutoff / (fps / 2), 0.99)
    b, a = butter(order, wn)
    return filtfilt(b, a, x) if len(x) > 3 * (order + 1) * 2 else x


def fill_gaps(x, ok):
    """Linear interpolation over samples where ok is False (per column)."""
    x = np.asarray(x, float).copy()
    if ok is None or ok.all() or not ok.any():
        return x
    idx = np.arange(len(x))
    x[~ok] = np.interp(idx[~ok], idx[ok], x[ok])
    return x


def side_angles(J, s):
    sh, el, wr, hip, kn, an = (J[f'{s}_{k}'] for k in ('sh', 'el', 'wr', 'hip', 'kn', 'an'))
    return {
        'knee_flex': 180 - joint_angle(hip, kn, an),
        'hip_flex': 180 - joint_angle(sh, hip, kn),
        'shoulder_elev': joint_angle(el, sh, hip),
        'elbow_flex': 180 - joint_angle(sh, el, wr),
    }


def all_angles(J, up):
    """J: dict canonical joint -> (T, d) array (d = 2 or 3). up: (d,) unit vector pointing up.
    Returns raw (unfiltered) angle curves for both sides plus trunk/pelvis angles."""
    up = _unit(np.asarray(up, float))
    out = {}
    for s in ('l', 'r'):
        for k, v in side_angles(J, s).items():
            out[f'{s}_{k}'] = v
    mid_sh = (J['l_sh'] + J['r_sh']) / 2
    mid_hip = (J['l_hip'] + J['r_hip']) / 2
    t = mid_sh - mid_hip
    out['trunk_lean'] = np.degrees(np.arccos(np.clip(np.sum(_unit(t) * up, -1), -1, 1)))
    ml = J['l_hip'] - J['r_hip']
    if t.shape[-1] == 3:
        ml_h = _unit(_horiz(ml, up))
        # signed lateral tilt: positive = toward the left hip
        out['trunk_tilt'] = np.degrees(np.arctan2(np.sum(t * ml_h, -1), np.sum(t * up, -1)))
        ap = _unit(np.cross(up[None], ml_h))
        out['trunk_flex'] = np.degrees(np.arctan2(np.abs(np.sum(t * ap, -1)), np.sum(t * up, -1)))
        # trunk axial rotation: shoulder line relative to hip line, horizontal plane
        out['trunk_rot'] = _signed_horiz_angle(ml, J['l_sh'] - J['r_sh'], up)
        # pelvis yaw relative to its median orientation in the trial
        ref = np.median(_unit(_horiz(ml, up)), 0, keepdims=True).repeat(len(ml), 0)
        out['pelvis_yaw'] = _signed_horiz_angle(ref, ml, up)
        shl = J['l_sh'] - J['r_sh']
        ref = np.median(_unit(_horiz(shl, up)), 0, keepdims=True).repeat(len(shl), 0)
        out['shoulder_yaw'] = _signed_horiz_angle(ref, shl, up)
        for s in 'lr':
            fa = J[f'{s}_wr'] - J[f'{s}_el']
            out[f'{s}_forearm_yaw'] = _signed_horiz_angle(ml, fa, up)      # rotation about the vertical
            out[f'{s}_forearm_vert'] = np.degrees(np.arccos(np.clip(np.sum(_unit(fa) * up, -1), -1, 1)))
    else:
        ml_x = np.sign(np.nanmedian(ml[:, 0]))
        ml_x = 1.0 if not np.isfinite(ml_x) or ml_x == 0 else ml_x
        out['trunk_tilt'] = np.degrees(np.arctan2(ml_x * t[:, 0], np.sum(t * up, -1)))
        out['trunk_flex'] = out['trunk_lean']
    return out


def exercise_angles(J, up, fps, cfg, ok=None, side=None, cutoff=4.0):
    """Filtered angle curves for one exercise config.
    cfg keys: primary, secondary, comp (names without side prefix for limb angles).
    Side = the side with the larger primary range unless given. 'contra_*' names
    refer to the opposite side. ok: optional (T,) bool of valid frames."""
    A = all_angles(J, up)
    limb = {'knee_flex', 'hip_flex', 'shoulder_elev', 'elbow_flex', 'forearm_yaw', 'forearm_vert'}
    if side is None and cfg.get('side') == 'b':
        side = 'b'
    if side is None:
        if cfg['primary'] in limb:
            rom = {s: np.ptp(lowpass(fill_gaps(A[f'{s}_{cfg["primary"]}'], ok), fps, cutoff)) for s in 'lr'}
            side = max(rom, key=rom.get)
        else:
            side = 'b'
    o = {'l': 'r', 'r': 'l', 'b': 'l'}[side]

    def get(name):
        if name.startswith('contra_'):
            return A[f'{o}_{name[7:]}']
        if name in limb:
            if side == 'b':
                return (A[f'l_{name}'] + A[f'r_{name}']) / 2
            return A[f'{side}_{name}']
        return A[name]

    keys = [cfg['primary']] + list(cfg['secondary']) + list(cfg['comp'])
    return {k: lowpass(fill_gaps(get(k), ok), fps, cutoff) for k in keys}, side
