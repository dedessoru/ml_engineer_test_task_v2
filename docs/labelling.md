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
Near-duplicates inflate TP counts slightly (a predicted box can match either copy).

Labels: `data/labels/train_{A,B,C,D}/`

---

## ADD (5 fps, 54 frames, forward-looking highway)

Auto-labelling at 1920 px found 25 510 boxes at conf ≥ 0.05. After CVAT review (5 fps, full
resolution):

| Step | Description | Δ boxes |
|------|-------------|---------|
| Remove FP | YOLO fired on road markings, signs, trees | −486 |
| Add FN | 0 missed true vehicles added | +0 |
| **Post-review total** | | **6 459** |
| Dedup (IoU ≥ 0.9) | YOLO detected same vehicle twice under two COCO classes | **−353** |
| **Final GT (ADD_reviewed_dedup)** | | **6 106** |

Average FPs removed per frame: 9.0. Average FNs added: 0.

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

Result: approximately 60% of propagated boxes were visually unconfirmed when inspected
against the actual 5 fps frames (boxes drifted onto empty road between cuts). The clip
contains a camera cut that invalidates the homography assumption. The 5 fps labels were
discarded; clip C remains at 1 fps.

Code: `scripts/experiments/densify_C.py` (stub with the approach; the dense labels are
in `data/dense/C/` locally but are not committed and are excluded from training by the
`forbidden_clip_patterns` guard in `vehdet/config.py`).
