"""Evaluation helpers: repetition banks, leave-one-subject-out scoring, baselines, statistics."""
import numpy as np
import pandas as pd
from dtaidistance import dtw
from scipy.optimize import minimize
from scipy.stats import spearmanr, rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score

from .core import resample
from .kin import CANON
from . import method as M

KP_LEN = 50


# ----------------------------------------------------------------------------- repetition bank
def _kp_traj(J, s, e):
    """Keypoint representation of the keypoint NCC/DTW baselines: per-frame bounding-box-normalised joint coordinates (x/w, y/h),
    flattened, resampled to KP_LEN frames."""
    X = np.stack([J[k][s:e + 1] for k in CANON], 1).astype(float)   # (t, 12, d)
    X[~np.isfinite(X)] = np.nan
    for j in range(X.shape[1]):
        for d in range(X.shape[2]):
            ok = np.isfinite(X[:, j, d])
            if ok.any() and not ok.all():
                X[:, j, d] = np.interp(np.arange(len(X)), np.where(ok)[0], X[ok, j, d])
    lo, hi = np.nanmin(X, 1, keepdims=True), np.nanmax(X, 1, keepdims=True)
    Xn = (X - lo) / (hi - lo + 1e-9)
    Xn = np.nan_to_num(Xn.reshape(len(Xn), -1))
    return np.stack([resample(Xn[:, j], KP_LEN) for j in range(Xn.shape[1])], 1)


def reps_from_trial(trial, cfg, segs=None, R=None, own_rom=False):
    """Return a list of repetition records for one trial.
    segs: list of (s, e, correct) ground-truth windows; None -> segment automatically
    (with reference R if given, otherwise with the trial's own range)."""
    out = []
    if segs is not None and cfg.get('side') != 'b':
        sides = {s: M.angles_for(trial, cfg, side=s)[0] for s in ('l', 'r')}
    else:
        A, side0 = M.angles_for(trial, cfg)
        sides = {side0: A}
    p = cfg['primary']
    if segs is None:
        side0 = next(iter(sides))
        theta = sides[side0][p]
        reps = M.segment_reps(theta, trial.fps, None if R is None else R.rom[p][0], None if R is None else R.period)
        segs = [(s, e, trial.correct) for s, _, e in reps]
    for i, (s, e, c) in enumerate(segs):
        s, e = max(int(s), 0), min(int(e), len(next(iter(sides.values()))[p]) - 1)
        if e - s < 5:
            continue
        side = max(sides, key=lambda k: np.ptp(sides[k][p][s:e + 1]))
        A = sides[side]
        f = M.rep_features(A, s, e, trial.fps, cfg)
        out.append(dict(dataset=trial.dataset, subject=trial.subject, exercise=trial.exercise, tid=trial.tid,
                        rep=i, s=s, e=e, correct=c, clin=trial.score, side=side, f=f,
                        kp=_kp_traj(trial.J, s, e), group=trial.meta.get('group')))
    return out


# ----------------------------------------------------------------------------- baselines
def _dtw(a, b, window=20):
    return dtw.distance_fast(np.ascontiguousarray(a, dtype=np.double), np.ascontiguousarray(b, dtype=np.double), window=window, use_pruning=False)


def angle_curves(rec, cfg, n=100):
    return [resample(rec['f'][k]['curve'], n) for k in [cfg['primary']] + list(cfg['secondary'])]


def ncc(a, b):
    a, b = a.ravel() - a.mean(), b.ravel() - b.mean()
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def baseline_scores(test, refs, cfg):
    """Training-free baselines; higher = better. 1-NN against the reference repetitions."""
    rc = [angle_curves(r, cfg) for r in refs]
    tc = angle_curves(test, cfg)
    d_ang = np.array([sum(_dtw(a, b) for a, b in zip(tc, c)) for c in rc])
    d_kp = np.array([np.mean([_dtw(test['kp'][:, j], r['kp'][:, j], 10) for j in range(test['kp'].shape[1])])
                     for r in refs])
    nccs = np.array([ncc(test['kp'], r['kp']) for r in refs])
    return d_ang, d_kp, nccs


def baseline_norms(refs, cfg, k=30, seed=0):
    """Typical within-reference distances, used to put keypoint and angle DTW on one scale (Guo-style fusion)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(refs), size=min(k, len(refs)), replace=False)
    sub = [refs[i] for i in idx]
    da, dk = [], []
    for i in range(len(sub)):
        a, b, _ = baseline_scores(sub[i], sub[:i] + sub[i + 1:], cfg) if len(sub) > 1 else (np.ones(1), np.ones(1), None)
        da.append(a.min()); dk.append(b.min())
    return max(np.median(da), 1e-6), max(np.median(dk), 1e-6)


# ----------------------------------------------------------------------------- supervised references
def raw_feature_vector(rec, R):
    """Hand-crafted kinematic features for the supervised baseline (same information DKS sees)."""
    cfg = R.cfg
    f = rec['f']
    v = []
    for k in M.keys_of(cfg):
        v += [f[k]['rom'], f[k]['peak'], f[k]['trough'], f[k]['absmax']]
    v += [f['_dur'], f['_sparc'], M.shape_dist(f[cfg['primary']]['curve'], R.template[cfg['primary']])]
    return np.array(v, float)


def fit_nonneg_logistic(Z, y, l2=1e-2):
    """Logistic regression on -log(component) with non-negative weights (monotone: worse component
    can only lower the score)."""
    X = np.c_[np.ones(len(Z)), Z]

    def nll(w):
        z = X @ w
        return np.sum(np.logaddexp(0, z) - y * z) / len(y) + l2 * np.sum(w[1:] ** 2)

    def grad(w):
        p = 1 / (1 + np.exp(-(X @ w)))
        g = X.T @ (p - y) / len(y)
        g[1:] += 2 * l2 * w[1:]
        return g
    w0 = np.zeros(X.shape[1])
    bounds = [(None, None)] + [(None, 0)] * Z.shape[1]   # higher -log(c) (worse) lowers P(correct)
    r = minimize(nll, w0, jac=grad, bounds=bounds, method='L-BFGS-B')
    return r.x


# ----------------------------------------------------------------------------- statistics
def cluster_bootstrap(df, fn, cluster='subject', B=2000, seed=0):
    """Percentile CI of fn(df) by resampling clusters (subjects) with replacement."""
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = list(groups)
    vals = []
    for _ in range(B):
        samp = pd.concat([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        try:
            v = fn(samp)
        except ValueError:
            continue
        if np.all(np.isfinite(v)):
            vals.append(v)
    vals = np.array(vals)
    return np.percentile(vals, [2.5, 97.5], axis=0), vals


def auc_safe(y, s):
    y = np.asarray(y)
    if len(np.unique(y)) < 2:
        return np.nan
    return roc_auc_score(y, s)


def macro_auc(df, col, by='exercise', label='correct'):
    return np.nanmean([auc_safe(g[label], g[col]) for _, g in df.groupby(by)])


def holm(pvals):
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    m = len(p)
    run = 0
    for i, j in enumerate(order):
        run = max(run, (m - i) * p[j])
        adj[j] = min(run, 1.0)
    return adj


def icc_2_1(x, y):
    """ICC(2,1): two-way random effects, absolute agreement, single measurement."""
    Y = np.c_[x, y]
    n, k = Y.shape
    gm = Y.mean()
    msr = k * np.sum((Y.mean(1) - gm) ** 2) / (n - 1)
    msc = n * np.sum((Y.mean(0) - gm) ** 2) / (k - 1)
    sse = np.sum((Y - Y.mean(1, keepdims=True) - Y.mean(0, keepdims=True) + gm) ** 2)
    mse = sse / ((n - 1) * (k - 1))
    return (msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n)
