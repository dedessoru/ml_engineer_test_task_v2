# Vehicle Detector — Project Report

**Model:** `mobilenetv3_small_050` + FPN-lite + CenterNet heads, **324 197 parameters**
(budget < 500 000). Weights: `runs/final/model.pt` (1.4 MB, SHA-256 prefix `a17440e1`).
Frozen at commit `a1ec352`, tag `pre-eval-freeze`, 2026-12-01.

---

## 1. Goal and data

Detect vehicles (cars, buses, trucks) at 0–400 m slant range in forward/top-down drone footage;
target ≤ 500 k parameters. Five Pexels clips were available:

| Split | Clip | Scenario | Frames (1 fps) | 0–200 m boxes | 200–400 m boxes |
|-------|------|----------|---------------|--------------|----------------|
| Train | A | highway interchange, top-down | 20 | 100 | 643 |
| Train | B | rural highway, light traffic | 32 | 220 | 64 |
| Train | C | simple highway, top-down | 17 | 421 | 8 |
| Train | D | urban intersection | 25 | 1 747 | 14 |
| Eval  | eval\_city | city highway, top-down, 1 fps | 31 | 93 | **0** |

The original eval clip has zero 200–400 m boxes, so a sixth clip (**ADD**, forward-looking highway,
1920×1080, 10.8 s, 5 fps) was added as the main eval clip. This decision was made before training
from label statistics (`data/prepared/band_stats_train.csv`). The original eval clip is kept as a
secondary near-band check.

---

## 2. Labelling

Auto-labels: YOLO26x with COCO weights, no aerial pre-training.
Resolution 640 missed many distant vehicles; labelling used **~1280 px** for A–D and **1920 px** for ADD.

**Clips A–D (1 fps, hand-corrected in CVAT):**
Loaded 3 292 raw boxes; cleanup: 2 exact string duplicates dropped, 5 boxes clipped to frame,
0 degenerate boxes. 94 frames total.

**ADD (5 fps, 54 frames):**
9.0 auto-detected boxes removed per frame (YOLO FP at conf=0.05); 0 added (no missed vehicles).
Root cause of 353 duplicate boxes in the reviewed export: YOLO fired twice on the same vehicle
under different COCO classes (car + truck: 319 pairs, bus + truck: 39, bus + car: 6); after
collapsing to class 0 both survived CVAT review. Duplicates removed (IoU ≥ 0.9, keep larger box)
in `data/hand/ADD_reviewed_dedup/`. Region above the overpass (y < 100 px at 1920×1080) is
unreviewed and excluded from evaluation for both GT and predictions.

Vehicles below ≈ 6 px geometric-mean side (≈ 500 m slant range) were not labelled deliberately;
the detector ignores them in both training and evaluation.

**Negative result — densifying clip C:** Propagating 1 fps hand labels to 5 fps by homography
failed (≈60% of propagated boxes unconfirmed, drift onto empty road). Clip C kept at 1 fps.

---

## 3. Distance model

```
D = f_px × 2.85 m / sqrt(w × h)
```

`f_px = (1920/2) / tan(84°/2) = 909 px` (HFOV 84°, frames normalised to width 1920).
`2.85 m = sqrt(4.5 m × 1.8 m)` — orientation-independent vehicle dimension.
Output is **slant range**, not ground distance. Bands: 0–200 m (near) and 200–400 m (far).

**Data limitation:** 88% of far-band training boxes (643 of 729) come from a single top-down
clip (A). The model has seen very few 200–400 m vehicles from non-top-down angles.

---

## 4. Model

`mobilenetv3_small_050` ImageNet backbone (classifier removed) → 4-level FPN-lite
(strides 4/8/16/32) → three CenterNet heads (heatmap, log w/h, offset), stride 4.
Neck and heads use depthwise-separable convolutions, 64 channels.

| Component | Parameters |
|-----------|-----------|
| Backbone  | 272 288 |
| Neck (FPN)| 36 800 |
| Heads (hm/wh/off) | 15 109 |
| **Total** | **324 197** |

---

## 5. Training and validation

**Protocol:** leave-one-video-out CV on A–D (4 folds). Chosen iteration: **2500**
(earliest within 1% of best mean fold AP(0–400 m) = 0.431; iter 3000 dipped to 0.425,
exception rule not triggered). Final model: last checkpoint of `train_final.py` on all 4 clips.
Git tag `pre-eval-freeze` set before any eval clip was touched.

**Thresholds** (chosen on pooled CV validation, before seeing eval results):

| Threshold key | Value | Pooled val FA/min | Note |
|---|---|---|---|
| `max_f1` (primary) | **0.22** | 2 232 | maximises F1 on pooled val |
| `target_fa` (secondary) | **0.64** | 28.7 | FA ≤ 30/min target, met |

Full CV report: `runs/cv/report.md` · curves: `runs/cv/curves.png` · decisions: `runs/cv/decision.md`.

---

## 6. Results

Thresholds fixed before eval run; not changed after (rule 1). Eval access log: `runs/final/eval_access_log.txt`.
Centre-distance matching (primary): prediction centre within 0.5 × max(GT w, h).
GT and predictions below 6 px geometric-mean side ignored.

### ADD — main eval clip (10.8 s · 5 fps · forward highway · y ≥ 100 px excluded)

> **Note:** 10.8 s = 0.18 min of video. All FA/min values rest on this duration;
> even a few false alarms become hundreds per minute.

**Primary threshold: max\_f1 = 0.22**

| Band | GT | DR | Prec | FA/min | TTFD median | AP (centre) | AP@0.5-IoU |
|------|----|----|------|--------|-------------|-------------|-----------|
| 0–200 m | 1 334 | 87% | 38% | 10 594 | 0.0 s | 0.765 | 0.554 |
| 200–400 m | 2 847 | 54% | 66% | 4 428 | 0.0 s | 0.613 | 0.404 |
| all 0–400 m | 4 181 | 65% | 50% | 15 022 | — | 0.630 | 0.441 |

443 small GT boxes (< 6 px) ignored. TTFD tracks: 0–200 m 55/69 detected, mean 0.17 s;
200–400 m 84/168 detected, mean 0.35 s.

**Secondary threshold: target\_fa = 0.64**

| Band | GT | DR | Prec | FA/min |
|------|----|----|------|--------|
| 0–200 m | 1 334 | 21% | 96% | 67 |
| 200–400 m | 2 847 | 12% | 100% | 6 |
| all 0–400 m | 4 181 | 15% | 98% | 72 |

---

### eval\_city — secondary eval (31 s · 1 fps · top-down · 0 far-band GT)

**Primary threshold: max\_f1 = 0.22**

| Band | GT | DR | Prec | FA/min | AP (centre) | AP@0.5-IoU |
|------|----|----|------|--------|-------------|-----------|
| 0–200 m | 93 | 100% | 7% | 2 588 | 0.187 | 0.001 |
| 200–400 m | 0 | — | — | 743 | — | — (noisy) |

DR = 100% by centre rule; AP@0.5-IoU = 0.001 reveals poor box localization.
The model fires densely over the road surface and centre-matches all 93 GT boxes,
but boxes are not accurate enough to reach IoU ≥ 0.5. This clip differs from the
training distribution (different texture, very close vehicles, ground-plane geometry).

**Secondary threshold: target\_fa = 0.64**

| Band | GT | DR | Prec | FA/min |
|------|----|----|------|--------|
| 0–200 m | 93 | 2% | 9% | 39 |

Full metrics: `runs/final/eval_ADD/metrics.json`, `runs/final/eval_eval_city/metrics.json`.

---

## 7. Sample overlay frames

Green = GT box · Red = prediction above max\_f1 threshold.

**ADD** (frames 1, 14, 27, 40, 54): `deliverables/overlays_ADD/`
**eval\_city** (frames 1, 8, 16, 23, 31): `deliverables/overlays_eval_city/`
Videos (H.264 MP4): `deliverables/overlay_ADD.mp4` · `deliverables/overlay_eval_city.mp4`

---

## 8. What was not done and why

| What | Why not |
|------|---------|
| Knowledge distillation from YOLO26x | Out of scope; separate training loop required |
| Additional data or clips | No other labelled aerial vehicle data was added |
| 5 fps labels for train clips A/B/D | Homography propagation failed on clip C; not attempted elsewhere |
| TTFD on train clips | Train clips evaluated only via CV; direct eval forbidden by rule 1 |
| Hyperparameter search | Single default config; CV for iteration and threshold only |

---

## 9. AI use

Claude (Anthropic Sonnet 4.6) assisted with planning, script authoring (`scripts/label_edit_stats.py`,
`vehdet/` package), debugging, and this README. All numeric results come directly from the
pipeline scripts; none are hand-crafted. All decisions (thresholds, iteration count, overpass Y,
dedup rule) were committed before the eval run (`runs/cv/decision.md`, commit `371128c`).
