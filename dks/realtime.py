"""Streaming DKS: score repetitions while the exercise is being performed.

Feed one pose per frame (the twelve canonical joints, 2D pixels or 3D metres). A repetition is scored as soon as
the primary angle has returned towards rest after its peak. The first ``k_cal`` repetitions calibrate the
personal reference; every later repetition is scored against it and receives a feedback message.

    s = StreamingDKS('r_squat', fps=30, population=pop)      # pop: (Reference, Ref2) for this exercise, optional
    for frame in stream:
        for ev in s.push(joints):                              # joints: {'l_sh': (x, y), ...} or None
            print(ev)

Angles are filtered with the same zero-phase 4 Hz filter as offline scoring, applied to a sliding window, so a
repetition is reported about ``tail_s`` seconds after it ends. Scoring one repetition takes well under a
millisecond on a laptop CPU; the frame rate is limited by the pose estimator.
"""
import numpy as np
from .configs import EXERCISES
from .datasets import Trial
from .kin import CANON
from . import method as M, method2 as M2, personal as P


class StreamingDKS:
    def __init__(self, exercise, fps, dim=2, up=None, k_cal=P.K_DEFAULT, population=None, window_s=20.0,
                 tail_s=0.5, step_s=0.2):
        self.cfg = EXERCISES[exercise]
        self.exercise, self.fps, self.dim = exercise, float(fps), dim
        self.up = np.asarray(up if up is not None else ([0, -1.0] if dim == 2 else [0, 1.0, 0]), float)
        self.k_cal, self.population = k_cal, population
        self.win, self.tail, self.step = int(window_s * fps), int(tail_s * fps), max(1, int(step_s * fps))
        self.buf = {k: [] for k in CANON}
        self.t0 = 0                      # absolute index of buf[...][0]
        self.n = 0                       # frames received
        self.last_end = -1               # absolute end frame of the last emitted repetition
        self.side = None
        self.cal, self.R, self.R2 = [], None, None
        self.results = []

    @property
    def calibrated(self):
        return self.R is not None

    def push(self, joints):
        """Add one frame. joints: {canonical name: (d,) array}, or None when no person was detected."""
        for k in CANON:
            v = None if joints is None else joints.get(k)
            self.buf[k].append(np.full(self.dim, np.nan) if v is None else np.asarray(v, float)[:self.dim])
        self.n += 1
        if len(self.buf[CANON[0]]) > self.win:
            drop = len(self.buf[CANON[0]]) - self.win
            for k in CANON:
                del self.buf[k][:drop]
            self.t0 += drop
        return self._update() if self.n % self.step == 0 else []

    def _trial(self):
        J = {k: np.array(v) for k, v in self.buf.items()}
        ok = np.all([np.isfinite(v).all(1) for v in J.values()], 0)
        if ok.sum() < max(10, int(0.5 * len(ok))):
            return None
        return Trial('stream', 'patient', self.exercise, 'live', J, self.up, self.fps, ok)

    def _update(self):
        t = self._trial()
        if t is None:
            return []
        A, side = M.angles_for(t, self.cfg, side=self.side)
        p = self.cfg['primary']
        theta = A[p]
        R = self.R
        reps = M.segment_reps(theta, self.fps, None if R is None else R.rom[p][0], None if R is None else R.period)
        events = []
        for s, _, e in reps:
            if self.t0 + s < self.last_end or e > len(theta) - 1 - self.tail:
                continue          # already reported (boundaries can shift by a frame as the window moves) or not finished
            if self.side is None and self.cfg.get('side') != 'b':
                self.side = side
                A, _ = M.angles_for(t, self.cfg, side=self.side)
            TA = M2.trial_angles(t)
            rec = dict(s=s, e=e, side=self.side or side, f=M.rep_features(A, s, e, self.fps, self.cfg))
            rec['x'] = M2.body_curves(TA, s, e, rec['side'])
            self.last_end = self.t0 + e
            events.append(self._handle(rec, self.t0 + s, self.t0 + e))
        return events

    def _handle(self, rec, s_abs, e_abs):
        if not self.calibrated:
            self.cal.append(rec)
            if len(self.cal) >= self.k_cal:
                self.R, self.R2 = P.personal_reference(self.cal, self.cfg, self.population)
            return dict(type='calibration', n=len(self.cal), of=self.k_cal, start=s_abs, end=e_abs)
        out = P.score(rec, self.R, self.R2, self.cfg)
        out.update(type='repetition', index=len(self.results) + 1, start=s_abs, end=e_abs)
        self.results.append(out)
        return out
