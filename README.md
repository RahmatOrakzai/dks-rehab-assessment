# Decomposed Kinematic Similarity (DKS)

Code and result tables for the paper *Decomposed Kinematic Similarity: Training-Free, Patient-Specific Assessment
of Rehabilitation Exercises*.

DKS compares every repetition of a rehabilitation exercise with three correct repetitions of the same person. Only
the robust scales come from correct repetitions of other people, so no model is trained and no incorrect repetition
has to be labeled. DKS works on joint angles from any pose source (motion capture, Kinect, MediaPipe) and reports
six components: amplitude, end range, shape, secondary joints, compensation and posture. The score is their
geometric mean. The weakest component, including tempo and smoothness, determines the feedback message. Scoring a
repetition takes about half a millisecond on one CPU core.

**Conditions of use.** With 2D poses, record the calibration repetitions and all later repetitions from the same
camera view. At the default threshold of 0.7, many correct repetitions also receive a correction message. DKS has
not been validated for unsupervised use by patients and is research code, not a medical device.

## Repository layout

| Path | Contents |
|---|---|
| `dks/` | The method: canonical joints and angles (`kin.py`), exercise configurations (`configs.py`), segmentation and scoring (`core.py`, `method.py`, `method2.py`), personal reference (`personal.py`), streaming scorer (`realtime.py`), dataset loaders (`datasets.py`, `mp_loader.py`), baselines and statistics (`evalkit.py`) |
| `scripts/` | Experiments, analysis, figures, and the real-time demonstration (see below) |
| `results/` | Per-repetition scores and components for every dataset, pose source and method |
| `results/personal_checks/` | Summary tables of the personal-reference analyses in the paper: accuracy, camera view, repetition order, correction messages, ablation and number of labeled people |
| `rating_study/` | The clinician rating form template, rater instructions and the analysis plan |

The datasets and the clinicians' individual ratings are not included.

## Installation

Python 3.10 or later.

```
pip install -r requirements.txt
```

Run all commands from the repository root with `PYTHONPATH=.` and single-threaded BLAS (`OMP_NUM_THREADS=1`).

## Using DKS

```python
from dks import personal as P

pop = P.population_reference(pool, cfg)         # once per exercise: correct repetitions of other people
R, R2 = P.personal_reference(cal, cfg, pop)     # three correct repetitions of the patient
out = P.score(rec, R, R2, cfg)                  # out['score'], out['components'], out['message']
```

Repetition records come from `dks.evalkit.reps_from_trial` with `dks.method2.add_body_curves`. For live input,
`dks.realtime.StreamingDKS` takes one pose per frame, uses the first three repetitions for calibration and scores
every later repetition as soon as it is completed.

### Real-time demonstration (webcam or video file)

```
PYTHONPATH=. python scripts/build_population_reference.py rehab_c17 refs/population_2d.pkl   # once
PYTHONPATH=. python scripts/realtime_demo.py --exercise r_squat --model pose_landmarker_full.task \
        --population refs/population_2d.pkl [--video clip.mp4] [--log session.csv]
```

The demo needs `mediapipe` and `opencv-python` and the MediaPipe Pose Landmarker model (`pose_landmarker_full.task`,
from the MediaPipe model page). Perform three correct repetitions first; every later repetition is shown with its
score and message. Exercises: `r_arm_abduction`, `r_arm_vw`, `r_pushup`, `r_leg_abduction`, `r_lunge`, `r_squat`, or
any configuration in `dks/configs.py`.

## Datasets

Download the public datasets from their original sources and accept their licences:

| Dataset | Source |
|---|---|
| UI-PRMD (Vakanski et al., *Data* 2018, doi:10.3390/data3010002) | https://zenodo.org/records/23104965 |
| KIMORE (Capecci et al., *IEEE TNSRE* 2019, doi:10.1109/TNSRE.2019.2923060) | https://vrai.dii.univpm.it/content/kimore-dataset |
| REHAB24-6 (Černek et al., SISAP 2024, doi:10.1007/978-3-031-75823-2_2) | https://zenodo.org/records/13305826 |

Arrange them as

```
$DKS_DATA/kimore/       # CG/ and GPP/ folders of the release
$DKS_DATA/rehab/        # REHAB24-6: 2d_joints/, 3d_joints/, videos/, Segmentation.csv
$DKS_DATA/uiprmd/       # Vicon position files (unzip Movements.zip and Incorrect Movements.zip)
$DKS_UIPRMD_SEG/seg/Segmented Movements
$DKS_UIPRMD_SEG/incseg/Incorrect Segmented Movements
```

and set `DKS_DATA` (default `./data`) and `DKS_UIPRMD_SEG`. MediaPipe keypoints for REHAB24-6 are extracted with
`scripts/extract_mediapipe.py $DKS_DATA/rehab/videos <pose_landmarker_full.task> $DKS_DATA/rehab/mp`.

## Reproducing the paper

`<dataset>` is `uiprmd`, `kimore`, `rehab3d`, `rehab_c17`, `rehab_c18`, `rehab_mp17` or `rehab_mp18`; see the
docstring of each script for its arguments.

Personal reference and ST-GCN:

```
PYTHONPATH=. python scripts/exp_personal.py <dataset> results/personal_<dataset>.csv
PYTHONPATH=. python scripts/exp_stgcn.py <dataset> results/stgcn_<dataset>.csv
PYTHONPATH=. python scripts/exp_stgcn_ext.py <dataset> personal results/stgcn_personal_<dataset>.csv
PYTHONPATH=. python scripts/exp_stgcn_ext.py rehab3d curve results/stgcn_curve_rehab3d.csv
PYTHONPATH=. python scripts/exp_dks_curve.py rehab3d results/dks_curve_rehab3d.csv
PYTHONPATH=. python scripts/exp_latency_personal.py rehab3d results/latency_personal_rehab3d.json
PYTHONPATH=. python scripts/personal_checks.py results $DKS_DATA/rehab/Segmentation.csv results/personal_checks
```

`personal_checks.py` computes the personal-reference results reported in the paper. It tests only the repetitions
performed after calibration (855 per REHAB24-6 pose source). `make_personal_tables.py` provides its statistics; run on
its own, it also includes the 11 incorrect repetitions performed before the third calibration repetition (866), and
`results/table_personal.csv`, `results/table_curve*.csv` and `results/personal_numbers.json` are its output.

Population reference, controlled perturbations, pose error and counting:

```
PYTHONPATH=. python scripts/exp_main.py <dataset> base/e2_<dataset>.csv   # baselines
PYTHONPATH=. python scripts/exp_v2.py <dataset> fin/v2_<dataset>.csv      # DKS component deviations
PYTHONPATH=. python scripts/merge_final.py base fin results               # result tables
PYTHONPATH=. python scripts/exp_perturb.py results/e3_perturb.csv         # range, duration, compensation, secondary, tremor
PYTHONPATH=. python scripts/exp_perturb_curve.py results/e3c_perturb_curve.csv   # shape and posture
PYTHONPATH=. python scripts/exp_perturb_kp.py results/e3b_perturb_kp.csv  # joint-level reduction of the range
PYTHONPATH=. python scripts/exp_noise.py ...; python scripts/exp_noise_final.py ...   # synthetic pose error
PYTHONPATH=. python scripts/exp_counting.py ...                           # repetition counting
PYTHONPATH=. python scripts/analysis.py results figs                      # statistics and tables
```

Figures of the paper:

```
PYTHONPATH=. python scripts/make_pipeline_fig.py figs             # Figure 1
PYTHONPATH=. python scripts/make_paper_figures.py results figs    # Figures 2-5
```

`scripts/eval_v2.py` holds the comparison of aggregation designs on the UI-PRMD development set.
`scripts/exp_pilot_av_final.py` scores the 23 video clips of our earlier study, which are not public.

## Clinician rating study

`scripts/make_rating_set.py` selects the REHAB24-6 clips, `scripts/build_rating_package.py` builds the offline rating
form from `rating_study/rating_form_template.html`, and `scripts/analyse_ratings_v2.py` applies the analysis plan in
`rating_study/ANALYSIS_PLAN.md` to the raters' exported files.

## Related work

The keypoint NCC baseline re-implements the scoring of our earlier system: R. Ullah et al., *Scientific Reports* 15,
44784 (2025).

## Licence

MIT (see `LICENSE`). The datasets keep their own licences.
