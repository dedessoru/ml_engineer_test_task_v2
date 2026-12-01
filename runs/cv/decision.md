# Training Decisions

**Date:** 2026-12-01  
**Git commit at decision time:** aa24912a197af699c492799d6519bb9cb68f17a5  
**Status:** Thresholds and chosen iteration filled in after CV finishes (Stage C).

---

## 1. Primary operating threshold

**max_f1** from `runs/cv/thresholds.json` — the threshold that maximises F1 on the
pooled leave-one-video-out validation predictions.

Value: **TBD** (filled in Stage C)

## 2. Secondary threshold

**target_fa** — highest confidence score such that FA ≤ 30 false alarms per minute
on pooled validation.

Value: **TBD** (filled in Stage C)

The README main table uses the **primary (max_f1)** threshold.

## 3. Iteration count

Chosen by `train_cv.py` rule 1: earliest evaluated iteration whose mean validation
AP (0–400 m, centre match) over 4 folds is within 1 % of the best.

Value: **TBD** (filled in Stage C)

**Exception rule (decided now, before seeing CV results):**  
If the chosen iteration equals the *last* evaluated iteration AND the mean AP rose
by more than 2 % between the last two evaluation points, rerun CV once with
`iters=5000` — provided at least 3 hours remain before 13:00.  
Otherwise keep the result as is.

Final model = **last** checkpoint of `train_final.py` (not the checkpoint at chosen iter).

## 4. Matching rule

Centre distance < 0.5 × max(GT width, GT height).  
IoU ≥ 0.3 and AP@0.5-IoU reported for comparison only.

## 5. Minimum box size

GT and predictions with geometric-mean side < **6 px** (at width 1920) are ignored:
neither counted as TP/FN nor as FP. Equivalent to ~500 m slant range.

## 6. ADD evaluation region

Region above the overpass (y < **Y px**) is unreviewed and excluded from evaluation
for both GT and predictions.

Proposed Y: **100** (lower edge of overpass ≈ 90 px + 10 px margin).  
Confirmed Y: **TBD** — awaiting user confirmation (Stage B WAIT).

Reason: vehicles above the overpass deck cannot be seen from the drone's vantage
point and were not labelled.
