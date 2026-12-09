"""Build the population reference used for the robust scales of the personal reference.
For every exercise of the dataset, all correct repetitions of all subjects are summarized once and saved.
Usage: python build_population_reference.py <dataset> <out.pkl>
  dataset: rehab_c17 (2D, for camera input), rehab3d (3D), uiprmd, ...   (see exp_main.load)"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from exp_main import load, gt_segs, is_ref
from dks import evalkit as E, method2 as M2, personal as P
from dks.configs import EXERCISES


def main(name, out):
    T = load(name)
    refs = {}
    for ex in sorted({t.exercise for t in T}):
        cfg = EXERCISES[ex]
        TT = [t for t in T if t.exercise == ex]
        pool = [r for t in TT for r in M2.add_body_curves(t, E.reps_from_trial(t, cfg, segs=gt_segs(t)))
                if is_ref(r, TT[0].dataset)]
        refs[ex] = P.population_reference(pool, cfg)
        print(ex, len(pool), 'reference repetitions', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    P.save_population(refs, out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
