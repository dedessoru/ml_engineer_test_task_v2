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
