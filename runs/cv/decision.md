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

Region above the overpass (y < **100 px**) is unreviewed and excluded from evaluation
for both GT and predictions. Y confirmed by user on 2026-12-01.

Reason: vehicles above the overpass deck cannot be seen from the drone's vantage
point and were not labelled.

## 7. ADD GT deduplication

**353 boxes removed** from `data/hand/ADD_reviewed/labels/train` (IoU ≥ 0.9, keep
largest) → written to `data/hand/ADD_reviewed_dedup/labels/train`. Same rule applied
to the FROZEN auto labels (**359 boxes removed** →
`data/predictions/eval_ADD_forward_highway_imgsz1920_conf005_FROZEN_dedup`) so that
edit counts in `analysis/label_edits_ADD_dedup/summary.md` are not inflated by
the duplicates.

**Cause:** YOLO26x detected the same vehicle twice under two different COCO classes
(car+truck: 319 pairs, bus+truck: 39, bus+car: 6). After collapsing all vehicle
classes to class 0, both detections became indistinguishable in the YOLO label file
and both survived CVAT review.

**Consistency check — prepared/labels A-D (count only, no change; training already
drops exact string duplicates):**  
A: 7 pairs in 5 frames · B: 4 in 4 frames · C: 7 in 6 frames · D: 46 in 22 frames.
Small relative to frame box counts; noted, not fixed (outside scope).

**Stage E uses `data/hand/ADD_reviewed_dedup/labels/train` as `--gt` for ADD.**
