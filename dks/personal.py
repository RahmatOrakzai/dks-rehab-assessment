"""Personal reference for DKS.

The patient performs K correct repetitions (K = 3 by default) under supervision, for example at the start of a
session. Their location statistics (medians) and templates become the reference, so every later repetition is
compared with the patient's own correct performance. Three repetitions cannot estimate a spread, so the robust
scales come from a population reference built once from correct repetitions of other people. Nothing is trained
and no labels of incorrect repetitions are used.

    pop = population_reference(pool, cfg)              # once per exercise (correct repetitions of other people)
    R, R2 = personal_reference(cal, cfg, pop)          # K correct repetitions of the patient
    out = score(rec, R, R2, cfg)                       # every later repetition: score, components, message

Repetition records are the dictionaries produced by ``evalkit.reps_from_trial`` with the whole-body curves added by
``method2.add_body_curves`` (keys ``f``, ``x`` and ``side``).
"""
import copy
import pickle
import numpy as np
from . import method as M, method2 as M2

K_DEFAULT = 3


def population_reference(pool, cfg):
    """Scalar and curve references from correct repetitions of other people: (Reference, Ref2)."""
    return M.build_reference([r['f'] for r in pool], cfg), M2.Ref2(pool, cfg)


def personal_reference(cal, cfg, population=None):
    """Reference from the patient's calibration repetitions.

    With ``population`` (a pair from :func:`population_reference`), medians and templates come from ``cal`` and
    every robust scale from the population; this is the setting evaluated in the paper. Without it, scales also
    come from ``cal`` and fall back to the measurement-noise floors."""
    Rp, R2p = M.build_reference([r['f'] for r in cal], cfg), M2.Ref2(cal, cfg)
    if population is None:
        return Rp, R2p
    Rq, R2q = population
    R, R2 = copy.deepcopy(Rp), copy.deepcopy(R2p)
    for name in ('rom', 'peak', 'trough', 'absmax'):
        st, sq = getattr(R, name), getattr(Rq, name)
        for k in st:
            st[k] = (st[k][0], sq[k][1])
    R.shape_d, R.logdur, R.sparc = ((getattr(R, n)[0], getattr(Rq, n)[1]) for n in ('shape_d', 'logdur', 'sparc'))
    for k in R2.stat:
        if k in R2q.stat:
            R2.stat[k] = (R2.stat[k][0], R2q.stat[k][1])
    Zs = [R2._post_zs(r) for r in cal]
    for m, fn in M2.POOL.items():
        R2.post_ref[m] = (float(np.median([fn(z) for z in Zs])), R2q.post_ref[m][1])
    return R, R2


def score(rec, R, R2, cfg):
    """Score one repetition: overall score, the eight named components and the feedback message."""
    c, s, joint = M2.score_final(rec, R, R2)
    return dict(score=s, components=c, message=M.feedback(c, cfg, rec.get('side', 'b'), posture_joint=joint),
                posture_joint=joint)


def save_population(refs, path):
    """refs: {exercise: (Reference, Ref2)}."""
    with open(path, 'wb') as fh:
        pickle.dump(refs, fh)


def load_population(path):
    with open(path, 'rb') as fh:
        return pickle.load(fh)
