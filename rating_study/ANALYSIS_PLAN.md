# Clinician rating study: analysis plan (frozen 27 Nov 2026, before the second rater's file was opened)

Status when frozen: one rater (PT1) analysed and audited; PT3's export received 13 Nov and checked only for
completeness (66 blind, 60 feedback, 6 configuration answers). No PT3 rating value had been looked at.
Script: `code/analyse_ratings_v2.py`. `analyse_ratings.py` (v1) is kept for the record only.

## Data
- 60 original clips (repeats `_r` excluded from everything except intra-rater consistency).
- Raters: every complete export. PT1 used the form with only quality points 1 and 5 labelled; later raters
  saw all five points labelled. Per-rater results are reported next to consensus results for this reason.

## Clinician reference
- Quality: mean of the raters' 1-5 ratings.
- Correct/incorrect: majority; with an even number of raters a tie is "no majority" and the clip is left
  out of correctness analyses (count reported).
- Main error: the category shared by a majority of raters; otherwise none (count reported).

## Reliability
- Inter-rater: Cohen's kappa (correct), quadratic-weighted kappa and ICC(2,1) (quality), exact agreement on the
  main error; each with a 95% CI (subject-cluster bootstrap, 4000 resamples).
- Agreement of each rater and of the majority with the dataset label: percent and Cohen's kappa with CI.
- Intra-rater: ICC(2,1) on the 6 repeats with CI, described as short-interval consistency (repeats were shown
  within the same exercise block).

## Do the scores track clinicians? (primary)
- For every pose source (3D mocap, camera-17 and camera-18 projections, MediaPipe cameras 17 and 18) and every
  method (DKS, calibrated DKS, supervised, keypoint+angle DTW, angle DTW, keypoint DTW, keypoint NCC):
  Spearman rho with mean quality, pooled and within exercise (ranks centred within exercise); AUC against the
  majority correct/incorrect.
- 95% CIs and paired DKS-minus-method differences from a subject-cluster bootstrap (4000 resamples), two-sided
  p, Holm over all 30 DKS-vs-method comparisons (6 methods x 5 sources) for pooled rho.
- All five sources are reported. The video-derived sources (MediaPipe) are the deployable comparison because
  raters watched video; motion capture is reported as the best-case pose.

## Feedback
- Blind localisation: weakest DKS component vs the majority main error, through the MATCH map in
  `analyse_ratings.py` (unchanged); clips with no majority error, "none" or "other" are excluded. Chance level
  by permuting the weakest component within exercise (5000 permutations), one-sided p.
- Part 2 (unblinded) answers are reported descriptively and cross-tabulated with the same rater's blind
  answers (verdict agreement when blind correct/incorrect agreed vs disagreed with the verdict; "named deviation
  is the main problem" when the blind main error did vs did not match). Part 2 is not used as validation.

## Known design limitations to report
- The intended-movement example clips were the correct repetitions with the highest DKS score.
- The form always showed a deviation (no 0.7 "good repetition" threshold) and a verdict from a
  10th-percentile rule that the paper does not otherwise use.
- Clip ids and file names were ordered by label within exercise (not shown on screen).
- The random clip sample is somewhat favourable to DKS against the dataset labels (93rd percentile of the
  DKS-minus-Guo AUC gap over other seeds).
