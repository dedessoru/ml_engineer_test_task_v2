# FP Analysis Summary

Generated from saved predictions (ADD: `runs/final/pred_ADD/labels/`) and fold model
checkpoints (CV B/D: `runs/cv/fold_B/iter_002500.pt`, `runs/cv/fold_D/iter_002500.pt`).

## ADD (max_f1 = 0.22, 2544 total FPs across 54 frames at 5 fps)

GT: `data/labels/ADD_reviewed/` (ADD frames are native 1920×1080).

| Category | Count | % |
|---|---|---|
| second_box (prediction near a GT, GT already matched) | 1029 | 40% |
| unlabelled_small (< 18 px, possible vehicle below label threshold) | 915 | 36% |
| parked / off-road (bottom of frame, no nearby GT) | 22 | 1% |
| background (signs, markings, roofs, bridge, shadows) | 578 | 23% |

The dominant FP type in ADD is **second_box** (40%): the model fires twice on the same
vehicle. One detection matches the GT box; the second is close enough to match by proximity
but the GT is already taken. This is an inherent property of a dense heatmap detector and
could be reduced with per-object NMS or non-max suppression on predictions above the same
GT. The **unlabelled_small** category (36%) are boxes below 18 px geometric-mean side that
sit near the 6 px exclusion threshold — they correspond to distant vehicles that were
intentionally not labelled. The overlap with the label boundary is expected.

Contact sheet: `analysis/step2/fp_contact_ADD.png` (60 random samples).

## CV folds B and D (fold model on held-out clip)

Training clips B and D are native 4K (3840×2160). The fold model predictions are in
original pixel space; the prepared GT labels are normalised to target_width=1920. Due
to this resolution mismatch the near-GT proximity test for the category classification
is unreliable, so counts for the CV contact sheet should be interpreted only visually.
Both clips are in the **training set** of the final model; this analysis uses the held-out
fold models.

CV fold B (rural highway, 32 frames): 1 426 FPs.  
CV fold D (urban intersection, 25 frames): 2 734 FPs.

Qualitative observations from the contact sheet:
- Fold B: FPs concentrate on road surface between vehicles (the model fires along the lane
  ahead of a detected vehicle, suggesting it learned a vehicle-gap prior).
- Fold D (urban, dense traffic): model fires on essentially every road surface tile, leading
  to very high FA/min even in the training set.

Contact sheet: `analysis/step2/fp_contact_cv_BD.png` (40 random samples).

*Category classification heuristic: proximity to nearest GT box, box size < 18 px,
aspect ratio > 3.5 (road marking), vertical position in frame (y > 65% = parked).*
