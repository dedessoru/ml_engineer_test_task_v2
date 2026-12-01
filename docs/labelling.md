# Labelling Details

## Auto-labelling setup

Auto labels were generated with YOLO26x (COCO pretrained weights, no aerial fine-tuning).
Score threshold 0.05 was used for initial label generation to maximise recall; reviewers
removed false positives in CVAT. Inference resolution:
- Clips A–D: ~1280 px (original native resolution varies; model ran at the resolution that
  best covered the vehicles without excessive false positives)
- ADD: 1920 px (target_width of the detector, matching the eval setup)

All boxes were collapsed from 80 COCO classes to class 0 (vehicle).

---

## Clips A–D (1 fps, hand-reviewed in CVAT)

| Clip | Frames | Raw boxes (CVAT export) | Band 0–200 m | Band 200–400 m | Band >400 m |
|------|--------|-------------------------|--------------|----------------|-------------|
| A    | 20     | 749                     | 100          | 643            | 6           |
| B    | 32     | 353                     | 220          | 64             | 69          |
| C    | 17     | 429                     | 421          | 8              | 0           |
| D    | 25     | 1 761                   | 1 747        | 14             | 0           |
| **Total** | **94** | **3 292** | **2 488** | **729** | **75** |

Source: `data/prepared/band_stats_train.csv` (scenario=width_1920).

Cleanup applied by the data loader (not in the labels):
- 2 exact string duplicates dropped (identical YOLO lines in the same file)
- 5 boxes clipped to frame boundary
- 42 boxes in clip B with geometric-mean side < 6 px are ignored in metrics (not removed)

**64 near-duplicates remain in A–D** (IoU ≥ 0.9 pairs): A:7, B:4, C:7, D:46. These were
found during ADD dedup analysis, after training had completed. The training loader's exact-
string dedup does not catch near-duplicates. This is a known data-quality limitation.
Effect on CV metrics goes both ways: an unmatched duplicate GT counts as a missed vehicle (lower DR), while a second predicted box on the same vehicle can match the second copy (one FP becomes a TP). About 2% of A-D boxes are affected.

Labels: `data/labels/train_{A,B,C,D}/`

---

## Rule 2 edit counts for A-D

Comparison of the auto labels imported into CVAT (`data/cvat/*_cvat*.zip`) with the reviewed
labels (`data/labels/train_*`), script `scripts/data/label_edits_AD.py`, result
`analysis/label_edits_AD/summary.md`. Greedy IoU matching: >= 0.7 unchanged, 0.3-0.7 adjusted.
Imported conf (confirmed by the author): A 0.05, B-D 0.15 (on D a lower conf boxed groups of
cyclists as one object and added many artefacts, so it was set back to 0.15). These are also the
variants that need the fewest edits.

| Clip | Auto | Reviewed | Unchanged | Adjusted | Removed | Added |
|---|---|---|---|---|---|---|
| A | 671 | 749 | 621 | 2 | 48 | 126 |
| B | 222 | 353 | 222 | 0 | 0 | 131 |
| C | 431 | 429 | 415 | 1 | 15 | 13 |
| D | 1 071 | 1 761 | 958 | 9 | 104 | 794 |
| **all** | **2 395** | **3 292** | **2 216** | **12** | **167** | **1 064** |

---

## ADD (5 fps, 54 frames, forward-looking highway)

Auto-labelling at 1920 px found 25 510 boxes at conf ≥ 0.05. After CVAT review (5 fps, full
resolution):

| Step | Description | Δ boxes |
|------|-------------|---------|
| Remove FP | YOLO fired on road markings, signs, trees | −486 |
| Add FN | 2 missed vehicles added (frame 1, reviewed zone y >= 100) | +2 |
| **Post-review total** | | **6 459** |
| Dedup (IoU ≥ 0.9) | YOLO detected same vehicle twice under two COCO classes | **−353** |
| **Final GT (ADD_reviewed_dedup)** | | **6 106** |

In the reviewed zone (y >= 100 px), compared after dedup: 479 false positives removed (8.9 per frame), 2 vehicles added (`analysis/label_edits_ADD_dedup/summary.md`).

### Root cause of 353 duplicates

YOLO26x fires two detections on the same vehicle when that vehicle can be classified
as two different COCO classes (car + truck: 319 pairs; bus + truck: 39; bus + car: 6).
After collapsing all vehicle classes to class 0, both detections have identical class
and cannot be distinguished. Both survived CVAT review because CVAT shows them as
two separate boxes and reviewers confirmed both as vehicles.

Fix: IoU ≥ 0.9 → keep largest box. Applied to both GT (`ADD_reviewed_dedup/`) and the
FROZEN auto predictions (`ADD_frozen_auto_dedup/`) so that FP/FN edit counts in
`analysis/label_edits_ADD_dedup/` are not inflated by the same artefact.

### Overpass exclusion

The ADD clip shows a highway overpass in the top ~90 px of the 1080 p frame. Vehicles
on the overpass are partially occluded and not reliably labelable from this vantage point.
Region y < 100 px (original resolution) is excluded from both GT and predictions in all
ADD evaluation (`--ignore-above-y 100` in `evaluate_clip.py`).

Evidence: `analysis/add_bridge_check/` (annotated crops with Y=90/100/110/120 ruler marks).

Labels: `data/labels/ADD_reviewed/` (the final GT).  
Frozen auto labels: `data/labels/ADD_frozen_auto/` and `data/labels/ADD_frozen_auto_dedup/`.

---

## eval_city (1 fps, 31 frames, top-down highway)

Reviewed in CVAT. 93 GT boxes, all in the 0–200 m band (the clip has zero far-band vehicles
by design — it was the original eval clip provided with the task). The clip was chosen as a
second eval clip specifically because it has no far-band coverage (task rule 4 check).

Labels: `data/hand/eval_reviewed/` (not moved to data/labels/ because the eval clip labels
are coupled to the eval script invocation).

---

## Negative result — densifying clip C with homography

An attempt was made to propagate 1 fps hand labels for clip C to 5 fps by computing a
homography between consecutive frames and transforming bounding box corners.

Result: 2,038 of 3,385 propagated boxes (60%) were not confirmed by the detector, and
overlays showed boxes drifting onto empty road: between 1 fps keyframes a vehicle moves
several of its own lengths, so camera-motion compensation alone cannot place it. There is
no camera cut; the camera rises smoothly. The 5 fps labels were discarded; clip C remains
at 1 fps.

Code: `scripts/experiments/densify_C.py` (stub with the approach; the dense labels are
in `data/dense/C/` locally but are not committed and are excluded from training by the
`forbidden_clip_patterns` guard in `vehdet/config.py`).
