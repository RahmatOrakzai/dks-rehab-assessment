# Decomposed Kinematic Similarity (DKS)

Code for *Decomposed Kinematic Similarity: Interpretable, Training-Free Assessment of Rehabilitation Exercises
Across Motion Capture, Depth and Monocular Video* (manuscript submitted to IEEE Transactions on Neural Systems and
Rehabilitation Engineering).

DKS scores each repetition of an exercise against correct repetitions performed by *other* people. It works on
anatomical joint angles from any pose source (motion capture, Kinect, MediaPipe) and reports six named, monotone
components (amplitude, end range, shape, secondary joints, compensation, posture). The score is their geometric mean,
and the weakest component (including tempo and smoothness) becomes the feedback message. No training is needed.

## Repository layout

| Path | Contents |
|---|---|
| `dks/` | The method: canonical joints and angles (`kin.py`), exercise configurations (`configs.py`), segmentation and scoring (`core.py`, `method.py`, `method2.py`), dataset loaders (`datasets.py`, `mp_loader.py`), baselines and statistics (`evalkit.py`) |
| `scripts/` | Experiments, analysis and figure scripts (see below) |
| `results/` | The result tables used in the paper (per-repetition scores and components for every dataset, pose source and method) |
| `rating_study/` | The clinician rating form template, rater instructions and the pre-registered analysis plan |

The datasets and the clinicians' individual ratings are not included.

## Installation

Python 3.10 or later.

```
pip install -r requirements.txt
```

Run all commands from the repository root with `PYTHONPATH=.` and single-threaded BLAS (`OMP_NUM_THREADS=1`).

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

Reproduce the statistics, tables and figures from the included results:

```
PYTHONPATH=. python scripts/analysis.py results figs      # needs $DKS_DATA/rehab/Segmentation.csv
PYTHONPATH=. python scripts/make_pipeline_fig.py figs
```

Re-run the experiments from the raw data (`<dataset>` is `uiprmd`, `kimore`, `rehab3d`, `rehab_c17`, `rehab_c18`,
`rehab_mp17` or `rehab_mp18`; see the docstring of each script for its arguments):

```
PYTHONPATH=. python scripts/exp_main.py <dataset> base/e2_<dataset>.csv   # baselines
PYTHONPATH=. python scripts/exp_v2.py <dataset> fin/v2_<dataset>.csv      # DKS component deviations
PYTHONPATH=. python scripts/merge_final.py base fin results               # result tables
PYTHONPATH=. python scripts/exp_perturb.py ...                            # component specificity
PYTHONPATH=. python scripts/exp_perturb_kp.py ...                         # joint-level reduced excursion
PYTHONPATH=. python scripts/exp_noise.py ...; python scripts/exp_noise_final.py ...   # synthetic pose error
PYTHONPATH=. python scripts/exp_counting.py ...                           # repetition counting
PYTHONPATH=. python scripts/exp_latency.py ...                            # computational cost
```

`scripts/eval_v2.py` holds the development comparison on UI-PRMD that selected the final design.
`scripts/exp_pilot_av_final.py` scores the pilot clips of our previous study, which are not public.

## Clinician rating study

`scripts/make_rating_set.py` selects the REHAB24-6 clips, `scripts/build_rating_package.py` builds the offline rating
form from `rating_study/rating_form_template.html`, and `scripts/analyse_ratings_v2.py` applies the analysis plan in
`rating_study/ANALYSIS_PLAN.md` to the raters' exported files.

## Related work

The keypoint NCC baseline re-implements the scoring of our earlier system: R. Ullah et al., *Scientific Reports* 15,
44784 (2025).

## Licence

MIT (see `LICENSE`). The datasets keep their own licences.
