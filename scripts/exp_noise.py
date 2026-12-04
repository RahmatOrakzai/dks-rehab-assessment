"""E4b: synthetic pose-error propagation. Temporally correlated Gaussian noise (low-passed at 3 Hz,
SD sigma per joint axis) and burst frame dropout are injected into the reference-quality skeletons;
the full E1/E2 pipeline (reference built from equally degraded data) is then re-run.
Usage: python exp_noise.py <uiprmd|rehab3d> <sigma_cm> <dropout_frac> <out.csv>"""
import sys, os, copy
import numpy as np
from scipy.signal import butter, filtfilt
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import exp_main


def degrade(trials, sigma_cm, drop, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for t in trials:
        t = copy.copy(t)
        unit = 10.0 if t.dataset == 'UI-PRMD' else 0.01           # cm -> mm or m
        b, a = butter(2, min(3.0 / (t.fps / 2), 0.99))
        J = {}
        for k, v in t.J.items():
            n = rng.standard_normal(v.shape)
            if len(v) > 15:
                n = filtfilt(b, a, n, axis=0)
            n = n / (n.std(0, keepdims=True) + 1e-9)
            J[k] = v + sigma_cm * unit * n
        T = len(next(iter(J.values())))
        ok = np.ones(T, bool) if t.ok is None else t.ok.copy()
        if drop > 0:
            L = max(int(0.15 * t.fps), 1)                         # bursts of ~150 ms
            n_b = int(drop * T / L)
            for s in rng.integers(0, max(T - L, 1), n_b):
                ok[s:s + L] = False
        t.J, t.ok = J, ok
        out.append(t)
    return out


if __name__ == '__main__':
    name, sigma, drop, out = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
    base_load = exp_main.load
    exp_main.load = lambda n: degrade(base_load(n), sigma, drop)
    exp_main.main(name, out)
