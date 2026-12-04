"""E5: repetition counting on unsegmented recordings.
UI-PRMD (Vicon, full 10-repetition recordings, correct and incorrect) and REHAB24-6 videos
(mocap 3D, or MediaPipe on camera 17/18). Reference statistics (ROM, period) for the
reference-adaptive counter come from OTHER subjects' annotated repetitions (LOSO).
Usage: python exp_counting.py <uiprmd|rehab3d|rehab_mp17|rehab_mp18> <out.csv>"""
import sys, os, glob, re, warnings
import numpy as np, pandas as pd
from scipy.signal import find_peaks
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dks import datasets as D, method as M
from dks.configs import EXERCISES
warnings.filterwarnings('ignore')


def acf_count(theta, fps, span=None):
    """Autocorrelation counter (after Chander et al. 2025): dominant period from the autocorrelation
    of the primary-angle velocity, then peak detection with a period-based minimum distance."""
    v = np.gradient(theta)
    v = (v - v.mean()) / (v.std() + 1e-9)
    n = len(v)
    ac = np.correlate(v, v, 'full')[n - 1:] / n
    lo, hi = int(0.8 * fps), max(int(0.5 * n), int(0.8 * fps) + 2)
    pk, _ = find_peaks(ac[lo:hi])
    if not len(pk):
        return 0
    period = lo + pk[np.argmax(ac[lo:hi][pk])]
    rom = np.percentile(theta, 98) - np.percentile(theta, 2)
    peaks, _ = find_peaks(theta, distance=max(int(0.6 * period), 1), prominence=0.2 * rom)
    return _in(peaks, span)


def _in(peaks, span):
    peaks = np.asarray(peaks)
    if span is None:
        return len(peaks)
    return int(((peaks >= span[0]) & (peaks <= span[1])).sum())


def fixed_peaks(theta, prom=2.0, span=None):
    """Previous system: find_peaks with a fixed 2-degree prominence and no distance constraint."""
    return _in(find_peaks(theta, prominence=prom)[0], span)


def _episode_files():
    """Number of segmented episode files per (exercise, subject, correct) in the UI-PRMD release (all files,
    including those the loader later drops for missing markers: a dropped episode was still performed)."""
    root = os.environ.get('DKS_UIPRMD_SEG', os.path.join(os.path.dirname(D.ROOT), 'uiprmd'))
    cnt = {}
    for d, corr in [(os.path.join(root, 'seg', 'Segmented Movements', 'Vicon', 'Positions'), 1),
                    (os.path.join(root, 'incseg', 'Incorrect Segmented Movements', 'Vicon', 'Positions'), 0)]:
        for f in glob.glob(os.path.join(d, '*.txt')):
            m = re.match(r'm(\d+)_s(\d+)_e(\d+)_positions', os.path.basename(f))
            if m:
                k = (D.UIPRMD_EX[int(m.group(1))], f's{m.group(2)}', corr)
                cnt[k] = cnt.get(k, 0) + 1
    return cnt


def load(name):
    if name == 'uiprmd':
        full = D.load_uiprmd(segmented=False)
        seg = D.load_uiprmd(segmented=True)
        n = _episode_files()     # ground truth = episode files in the release, counted before any quality filter
        for t in full:
            t.reps_gt = [None] * int(n.get((t.exercise, t.subject, t.correct), 10))
        return full, seg
    if name.startswith('rehab_mp'):
        from dks.mp_loader import load_rehab_mp
        T = load_rehab_mp('c' + name[-2:])
    else:
        T = D.load_rehab('3d')
    return T, None


def ref_stats(pool, cfg):
    """Median primary ROM and period of the reference repetitions."""
    roms, durs = [], []
    for t, segs in pool:
        A, _ = M.angles_for(t, cfg)
        th = A[cfg['primary']]
        for s, e in segs:
            roms.append(np.ptp(th[s:e + 1])); durs.append((e - s) / t.fps)
    return float(np.median(roms)), float(np.median(durs))


def main(name, out):
    T, seg = load(name)
    rows = []
    for ex in sorted({t.exercise for t in T}):
        cfg = EXERCISES[ex]
        Tx = [t for t in T if t.exercise == ex]
        if seg is not None:
            src = [(t, [(0, len(t.J['l_sh']) - 1)]) for t in seg if t.exercise == ex and t.correct == 1]
        else:
            src = [(t, [(s, e) for s, e, c in t.reps_gt if c == 1]) for t in Tx]
        for t in Tx:
            pool = [(u, sg) for u, sg in src if u.subject != t.subject and sg]
            rom, per = ref_stats(pool, cfg)
            A, _ = M.angles_for(t, cfg)
            th = A[cfg['primary']]
            gt = len(t.reps_gt)
            r_ref = [p for _, p, _ in M.segment_reps(th, t.fps, rom, per)]
            r_self = [p for _, p, _ in M.segment_reps(th, t.fps)]
            row = dict(dataset=t.dataset, exercise=ex, subject=t.subject, tid=t.tid, correct=t.correct, gt=gt,
                       dks_ref=len(r_ref), dks_self=len(r_self), fixed_prom=fixed_peaks(th),
                       acf=acf_count(th, t.fps), frames=len(th))
            if seg is None:     # REHAB24-6: also count only inside the annotated exercise span (+-1 s)
                sp = (t.reps_gt[0][0] - t.fps, t.reps_gt[-1][1] + t.fps)
                row.update(dks_ref_span=_in(r_ref, sp), dks_self_span=_in(r_self, sp),
                           fixed_prom_span=fixed_peaks(th, span=sp), acf_span=acf_count(th, t.fps, sp))
            rows.append(row)
        print(ex, len(rows), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    for m in [c for c in ['dks_ref', 'dks_self', 'fixed_prom', 'acf', 'dks_ref_span', 'dks_self_span', 'fixed_prom_span', 'acf_span'] if c in df]:
        err = (df[m] - df['gt']).abs()
        print(f'{m:10s} MAE {err.mean():.2f}  OBO {(err <= 1).mean():.2f}  exact {(err == 0).mean():.2f}')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
