# Training Decisions — Chronological Record

All decisions below were committed **before** any eval clip was scored. The git commit hash
is recorded per decision. The eval run happened at 10:11–10:12 on 2026-12-01 (see
`runs/final/eval_access_log.txt`). No decision was made or changed after that.

---

## 2026-12-01 08:46 — Start CV

**Decision:** Run leave-one-video-out CV on clips A–D with iters=3000, eval_every=500.  
**Reason:** Standard protocol; 3000 iterations is 2× the original 1500 estimate to allow the
learning curve to plateau.  
**Evidence:** `runs/cv/log.jsonl` (fold start timestamps).  
**Commit:** 371128c (Stage A — decisions recorded before CV finished)

---

## 2026-12-01 08:51 — Overpass Y threshold for ADD

**Decision:** Exclude the region y < 100 px (original resolution, 1920×1080) from both GT
and predictions in ADD evaluation.  
**Reason:** The ADD clip contains a highway overpass in the first ~90 px of the frame. This
region is unreviewed in CVAT because vehicles on the overpass are occluded from the drone's
vantage point and cannot be labelled reliably.  
**Evidence:** `analysis/add_bridge_check/` — annotated crops of first/middle/last frames
with ruler marks at y=90/100/110/120 px. Lower edge of overpass is at ~90 px; 10 px margin
gives Y=100.  
**Confirmed by user:** 09:05, logged in `logs/progress.md`.  
**Commit:** 371128c

---

## 2026-12-01 09:05 — ADD duplicate box removal (IoU ≥ 0.9)

**Decision:** Remove duplicate boxes from ADD_reviewed CVAT export using IoU ≥ 0.9 keep-largest rule.
Write to `data/hand/ADD_reviewed_dedup/`; use this as GT for all ADD evaluation.  
**Reason:** `label_edit_stats.py` found 373 bidirectional nested pairs (373 pairs where both
boxes have IoU ≥ 0.9). Root cause: YOLO26x detected the same vehicle twice under two different
COCO classes (car+truck: 319 pairs, bus+truck: 39, bus+car: 6). After collapsing to class 0,
both boxes survived CVAT review.  
**Boxes removed:** 353 from ADD_reviewed → 6459 − 6106 = 353.  
Same rule applied to FROZEN auto labels → 359 boxes removed → `ADD_frozen_auto_dedup/`.  
**Consistency check on A–D:** 64 near-duplicates found (A:7, B:4, C:7, D:46). The training
data loader drops exact string duplicates; near-duplicates remain and are a known limitation.  
**Evidence:** `analysis/label_edits_ADD_dedup/summary.md`, `analysis/add_bridge_check/`.  
**Commit:** 99eb701 (Stage B)

---

## 2026-12-01 09:48 — Chosen iteration and thresholds (after CV)

**Decision (iteration):** Use iteration **2500**.  
**Rule:** Earliest evaluated iteration whose mean validation AP(0–400 m) over 4 folds is within
1% of the best.  
**Numbers:** 500→0.391, 1000→0.392, 1500→0.415, 2000→0.396, **2500→0.431**, 3000→0.425.
Best is 2500 (0.431); 1% tolerance gives 0.431×0.99=0.427; iter 3000 (0.425) is below this,
so the exception rule (force to last iter if chosen=last) does not apply. No rerun needed.  
**Evidence:** `runs/cv/cv_summary.json`, `runs/cv/curves.png`.

**Decision (primary threshold):** `max_f1 = 0.22`  
On pooled validation at 0.22: DR=0.547, Prec=0.335, FA/min=2232, F1 maximised.  

**Decision (secondary threshold):** `target_fa = 0.64`  
Target FA ≤ 30/min on pooled validation; achieved 28.7/min at 0.64. Target met.  

**Evidence:** `runs/cv/thresholds.json`, `runs/cv/report.md`.  
**Commit:** 8c5a0c4 (Stage C)

---

## 2026-12-01 09:48 — Add --ignore-above-y to evaluate_clip.py

**Decision:** Extend `scripts/train/evaluate_clip.py` with `--ignore-above-y` parameter.  
**Reason:** Required to apply the Y=100 exclusion to both GT and predictions during ADD evaluation.  
**Change:** 8 lines added; no change to matching logic, thresholds, or model.  
**Evidence:** `scripts/train/evaluate_clip.py` (parameter added at commit 8c5a0c4).

---

## 2026-12-01 10:11 — Final model frozen

**Decision:** Train final model on all clips A–D at iter=2500 (last checkpoint), freeze.  
**Verification:** SHA-256 of `runs/final/model.pt` = `a17440e1c745d30ee0afe529a94a247ac4f76fd8...`
(see `runs/final/meta.json:model_sha256`). Git tag `pre-eval-freeze` = commit a1ec352.  
**Commit:** a1ec352 (Stage D)

---

## 2026-12-01 10:11–10:12 — Single eval run (one-time)

**Rule 1 compliance:** Thresholds and iteration were fixed before this point. The eval run was
executed once, results recorded in `runs/final/eval_ADD/` and `runs/final/eval_eval_city/`.
No parameter was changed after seeing eval results.  
**Access log:** `runs/final/eval_access_log.txt` (4 entries: 2 predict + 2 evaluate).  
**Commit:** 91fbb58 (Stage E)

---

## Notes on CV interruption

During fold D a power outage paused training for about 3.5 minutes (between iterations
1,100 and 1,150; visible as a jump in time_s in runs/cv/fold_D/log.jsonl, ~09:37). Training
continued in the same process. Nothing was restarted and no setting was changed.

## No retraining after the eval run

After the eval run I considered retraining with the 64 near-duplicates in A-D removed. I did
not do it: the eval results had already been seen, so any retraining would no longer be a
clean test, and the effect is about 2% of the training boxes. The current model (2,500
iterations) and the single eval run are final.
