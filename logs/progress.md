# Training Progress Log

| Time  | Action |
|-------|--------|
| 08:42 | Unpacked vehdet_training.zip to project root (vehdet/, scripts/train/, tests/) |
| 08:43 | Installed missing timm dependency into .venv_ADD |
| 08:43 | Smoke-test passed: 324,197 params, all 4 folds, MPS, 200 iters (runs/cv_smoke/) |
| 08:46 | Started full CV: train_cv.py --set iters=3000 eval_every=500 --out runs/cv (bg task bwgue4t2z) |
| 08:50 | Stage A: created logs/progress.md, runs/cv/decision.md (thresholds/iter TBD) |
| 08:50 | Stage B start: unzipped data/hand/ADD.zip → data/hand/ADD_reviewed/ (54 frames) |
| 08:51 | Stage B: created analysis/add_bridge_check/ crops (first/middle/last + zoom at Y=90/100/110/120) |
| 08:51 | Stage B: proposed overpass Y=100 (lower edge ~90px + 10px safety); WAITING for confirmation |
| 09:05 | Stage B: Y=100 confirmed by user |
| 09:05 | Stage B: ran label_edit_stats.py --ignore-above-y 100 → analysis/label_edits_ADD/summary.md |
| 09:05 | Stage B: 9.0 FP removed/frame, 0 FN added; nested_boxes.csv: 373 exact duplicates + 128 one-way |
| 09:06 | Stage B: nested crops saved to analysis/label_edits_ADD/nested_crops/ (501 files + 2 contact sheets) |
| 09:06 | Stage B: WAIT — user to review nested boxes and fix or confirm |
| 09:20 | Stage B: user directed to fix duplicates in labels (not CVAT); 128 one-way pairs confirmed fine |
| 09:20 | Stage B cause: YOLO detected same vehicle twice with diff COCO classes (car+truck 319, bus+truck 39, bus+car 6) |
| 09:21 | Stage B dedup: 353 removed from ADD_reviewed_dedup, 359 from FROZEN_dedup (IoU>=0.9 keep largest) |
| 09:21 | Stage B check: A-D prepared labels — A:7, B:4, C:7, D:46 near-dups (count only, not changed) |
| 09:22 | Stage B: reran label_edit_stats.py on dedup dirs → analysis/label_edits_ADD_dedup/summary.md |
| 09:22 | Stage B: 8.9 FP/frame removed, 0 FN added, 173 remaining nested pairs (all legitimate overlaps) |
| 09:23 | Stage B: updated runs/cv/decision.md with dedup details; committed |
| 09:48 | Stage C: CV finished — chosen_iter=2500, max_f1=0.22, target_fa=0.64 |
| 09:48 | Stage C: exception rule not triggered (chosen=2500 ≠ last=3000, AP dipped at 3000) |
| 09:49 | Stage C: decision.md filled with thresholds; committed |
| 09:49 | Stage C: added --ignore-above-y to evaluate_clip.py |
| 10:11 | Stage D: train_final.py done — model.pt 1.4MB, iters=2500, git_commit=8c5a0c4 |
| 10:11 | Stage D: committed runs/final/{config,meta,thresholds,model}.pt; tagged pre-eval-freeze (a1ec352) |
| 10:12 | Stage E: unzipped eval.zip → data/hand/eval_reviewed/ |
| 10:12 | Stage E: started predict_clip.py on ADD (fps=5) and eval_city (fps=1); bg task bbly2mbaa |
| 10:18 | Stage E: predict done — ADD 25510 boxes, eval_city 13558 boxes (threshold=0.05) |
| 10:18 | Stage E: evaluate_clip.py on ADD (--ignore-above-y 100, --times frames.csv) |
| 10:18 | Stage E: evaluate_clip.py on eval_city (--fps 1) |
| 10:19 | Stage E: 5 overlay PNGs + H.264 video copied to deliverables/ per clip |
| 10:25 | Stage F: wrote README.md draft; WAITING for review |
