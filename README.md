# Vehicle Detector

Detect vehicles (cars, buses, trucks) at 0–400 m slant range in forward/top-down drone video.
Single class. Budget ≤ 500 k parameters. Numbers in this file come from files in `runs/`; none
are hand-crafted. Long tables → `docs/appendix_results.md`.

---

## TL;DR

**Model:** `mobilenetv3_small_050` + FPN-lite + CenterNet, **324 197 params** (budget ≤ 500 k).
Weights: `runs/final/model.pt` (1.4 MB, SHA-256 prefix `a17440e1`). Frozen 2026-12-01.

Two pre-committed thresholds: `max_f1 = 0.22` (primary, maximises F1 on pooled CV) and
`target_fa = 0.64` (secondary, FA ≤ 30/min on pooled CV, achieved 28.7/min).

**Main eval clip (ADD)** — 10.8 s · 5 fps · forward highway · y ≥ 100 px. FA/min is real time
at 5 fps; clip duration = 0.18 min. FA/min (formula FP×60/N\_frames) = FA/min ÷ 5 for reference.

| Threshold | Band | GT | DR | Prec | FA/min † | AP (centre) | AP@0.5-IoU |
|---|---|---|---|---|---|---|---|
| max\_f1 = 0.22 | 0–200 m | 1 334 | 87% | 38% | 10 594 | 0.765 | 0.554 |
| max\_f1 = 0.22 | 200–400 m | 2 847 | 54% | 66% | 4 428 | 0.613 | 0.404 |
| max\_f1 = 0.22 | **all** | **4 181** | **65%** | **50%** | **15 022** | **0.630** | **0.441** |
| target\_fa = 0.64 | 0–200 m | 1 334 | 21% | 96% | 67 | — | — |
| target\_fa = 0.64 | 200–400 m | 2 847 | 12% | 100% | 6 | — | — |
| target\_fa = 0.64 | **all** | **4 181** | **15%** | **98%** | **72** | — | — |

† FA/min (real time). 443 GT boxes < 6 px ignored. 54 frames · 5 fps · 0.18 min.

**Secondary eval clip (eval\_city)** — 31 s · 1 fps · top-down highway · 0 far-band GT.

| Threshold | Band | GT | DR (centre) | DR (IoU≥0.5) | FA/min |
|---|---|---|---|---|---|
| max\_f1 = 0.22 | 0–200 m | 93 | 100% | 17% | 2 588 |
| target\_fa = 0.64 | 0–200 m | 93 | 2% | — | 39 |

Centre DR = 100% because the model fires densely and finds every vehicle centre; IoU DR = 17%
because predicted boxes (median 25 px at original 2160 px resolution, ~22 px at 1920 px) are ~10×
smaller than the actual vehicles (median 261 px / ~232 px at 1920 px). See §Results for analysis.

---

## How to run

```bash
pip install -r requirements.txt

# Cross-validation (choose iteration and thresholds)
python scripts/train/train_cv.py --set iters=3000 eval_every=500 --out runs/cv

# Final model (after CV completes)
python scripts/train/train_final.py

# Score saved predictions (run once; writes to eval_access_log.txt)
python scripts/train/predict_clip.py \
    --frames data/images/eval_ADD_forward_highway \
    --out runs/final/pred_ADD --video --fps 5
python scripts/train/evaluate_clip.py \
    --name ADD --frames data/images/eval_ADD_forward_highway \
    --gt data/labels/ADD_reviewed \
    --pred runs/final/pred_ADD/labels \
    --fps 5 --times data/labels/ADD_frames.csv --ignore-above-y 100
```

Frame extraction and label setup: see `data/README.md`.

---

## Data and eval-clip choice

Five Pexels clips were available (see `data/README.md` for URLs). The original eval clip
(`eval_city`) has zero 200–400 m boxes — useless for the far band (task rule 4). A sixth
forward-looking highway clip (ADD, 1920×1080, 10.8 s, 5 fps) was added before training
based on `data/prepared/band_stats_train.csv`: the original clips had 643/729 (88%) far-band
boxes in a single top-down clip (A). ADD was reviewed before CV started. eval\_city is kept
as a secondary near-band sanity check.

---

## Labelling and review

**Clips A–D (1 fps, 94 frames):** auto-labels from YOLO26x, hand-corrected in CVAT.
Loader cleanup: 2 exact-string duplicates dropped, 5 boxes clipped to frame boundary.
3 292 raw boxes (A: 749, B: 353, C: 429, D: 1 761); 729 in the 200–400 m band.
See `docs/labelling.md` for full per-clip breakdown.

**A–D near-duplicates (found after training):** 64 IoU ≥ 0.9 pairs remain in the prepared
labels (A: 7, B: 4, C: 7, D: 46). The loader drops exact string duplicates but not
near-duplicates. Training was not rerun. This is a known data-quality limitation that
slightly inflates TP counts.

**ADD (5 fps, 54 frames):** 9.0 FP/frame removed (auto-detect fired on road markings,
signs, overpass structure), 0 GT boxes added. After CVAT review: 6 459 boxes.

**ADD duplicate finding:** 353 boxes removed by IoU ≥ 0.9 keep-largest rule. Root cause:
YOLO26x detected the same vehicle twice under two COCO classes (car+truck: 319, bus+truck:
39, bus+car: 6). After collapsing to class 0, both boxes survived review. Final GT:
`data/labels/ADD_reviewed/` (6 106 boxes). Same rule applied to auto predictions.

**Overpass exclusion:** Region y < 100 px (original 1920×1080) excluded from GT and
predictions in ADD evaluation (`--ignore-above-y 100`). Lower bridge edge ≈ 90 px + 10 px
margin. Evidence: `analysis/add_bridge_check/`.

**Negative result — densifying clip C:** Homography-based propagation of 1 fps labels to
5 fps failed: ~60% of propagated boxes drifted onto empty road between a camera cut. Clip C
stays at 1 fps. Code: `scripts/experiments/densify_C.py`.

---

## Distance model

```
D = f_px × 2.85 m / sqrt(w × h)
```

`f_px = (1920/2) / tan(84°/2) = 909 px` from HFOV 84° and target\_width = 1920.
`2.85 m = sqrt(4.5 m × 1.8 m)` — orientation-independent vehicle dimension.
Output is **slant range** (not ground distance). Bands: 0–200 m (near) and 200–400 m (far).

Boxes with geometric-mean side < 6 px are ignored in both GT and metrics (~500 m slant range).
These objects are not labelled deliberately; the detector suppresses them during training.

**Limitation:** 88% of far-band training boxes (643/729) come from a single top-down clip
(A). When A is held out in fold A, only 86 far-band training boxes remain (B: 64, C: 8,
D: 14 = 86). The far-band result in fold A reflects this near-zero training coverage.

---

## Model

`mobilenetv3_small_050` ImageNet backbone (classifier removed) → 4-level FPN-lite
(strides 4/8/16/32) → three CenterNet heads (heatmap, log w/h, offset), stride 4.
Neck and heads use depthwise-separable convolutions, 64 channels.

| Component | Params |
|---|---|
| Backbone (MobileNetV3-small-0.5) | 272 288 |
| Neck (FPN-lite) | 36 800 |
| Heads (heatmap + w/h + offset) | 15 109 |
| **Total** | **324 197** |

**What was cut to meet the 500 k budget:** full MobileNetV3-small is 1.59 M params (classifier
included). The 0.5 width multiplier halves channel counts; depthwise-separable convolutions
in neck and heads halve FLOPs; the classifier is removed. Script enforces the budget and
crashes if params ≥ 500 k.

---

## Validation protocol

Leave-one-video-out CV on A–D (4 folds, 3 000 iters, `eval_every=500`). Rule 1 compliance:
eval clips were not read during CV. The model never saw ADD or eval\_city during training.

**CV was interrupted by a power outage during one fold.** The fold was rerun from the last
checkpoint with identical settings. cv\_summary.json reflects the completed run.

**Iteration choice:** earliest iter within 1% of best mean fold AP(0–400 m). Best = 0.431
at iter 2500; iter 3000 gives 0.425 (below 0.431 × 0.99 = 0.427). Chosen: **2500**.
The exception rule (force to last iter if chosen = last) does not apply. No rerun needed.

**Thresholds** chosen on pooled CV validation (before any eval clip was scored):

| Key | Value | Pooled val FA/min |
|---|---|---|
| `max_f1` (primary) | 0.22 | 2 232 |
| `target_fa` (secondary) | 0.64 | 28.7 (target ≤ 30, met) |

**Planned v2 rerun was cancelled.** The current model is final.

Full CV tables: `docs/appendix_results.md`. Decisions log: `docs/decisions.md`.
Curves: `runs/cv/curves.png`. Access log: `runs/final/eval_access_log.txt`.

---

## Results and error analysis

### False positives — contact sheets and categories

60 random FP crops from ADD and 40 from CV folds B and D at max\_f1 = 0.22:
`analysis/step2/fp_contact_ADD.png`, `analysis/step2/fp_contact_cv_BD.png`.

ADD FP breakdown (heuristic classification):

| Category | Count | % |
|---|---|---|
| Second box on same vehicle | 1 029 | 40% |
| Unlabelled small vehicle (< 18 px) | 915 | 36% |
| Background (signs, markings, bridge) | 578 | 23% |
| Parked / off-road | 22 | 1% |

The dominant category is second-box: the heatmap detector fires two overlapping peaks on a
large vehicle. One matches the GT box; the other is FP by the greedy matching rule. The
unlabelled-small category shows detections near the 6 px threshold — intentionally not
labelled, so they appear as FP. Standard NMS would eliminate most second-box FPs.

CV fold B/D: `docs/appendix_results.md` §CV tables and `analysis/step2/fp_summary.md`.
Note: CV classification is unreliable for those clips (4K frames vs 1920 px label normalization).

### False-alarm reporting

Three representations (see `analysis/step2/fa_three_ways.json` and appendix):

| Clip | Threshold | FP | FA/frame | FA/min (real time) | FA/min (formula FP×60/N) |
|---|---|---|---|---|---|
| ADD | max\_f1 | 2 704 | 50.1 | 15 022 | 3 004 |
| ADD | target\_fa | 13 | 0.24 | 72 | 14 |
| eval\_city | max\_f1 | 1 721 | 55.5 | 3 331 | 3 331 |
| eval\_city | target\_fa | 20 | 0.65 | 39 | 39 |

ADD has 5 fps so FA/min (real time) = 5 × FA/min (formula). All headline tables use real time.

### eval\_city: why centre rule finds all, IoU fails

eval\_city GT vehicles have a median size of 261 px at original resolution (2160 px wide),
equivalent to ~232 px at the 1920 px target width. The model's training distribution has a
p90 vehicle size of 68.7 px for the largest clip (D at 1920 px); with 1.5× scale augmentation
the effective maximum is ~103 px. The eval\_city median (232 px) is **2.25× the training max**.
The model predicts small boxes (~22 px at 1920 px) near the vehicle centre activation. The
centre-distance rule (0.5 × max(GT\_w, GT\_h) ≈ 150 px tolerance) finds all 93 GT boxes; IoU
≥ 0.5 requires a 50% area overlap and finds only 17%.

Both metrics are reported; IoU@0.5 is the honest size-accuracy metric for this clip.
Full analysis: `analysis/step2/eval_city_sizes.md`.

### TTFD (time to first detection)

ADD, max\_f1 = 0.22, source: `runs/final/eval_ADD/metrics.json` and
`analysis/step2/ttfd_after_frame1.md`.

| Split | Band | Tracks | Detected | Never | Median TTFD | Mean TTFD |
|---|---|---|---|---|---|---|
| All tracks | 0–200 m | 69 | 55 | 14 | 0.0 s | 0.17 s |
| All tracks | 200–400 m | 168 | 84 | 84 | 0.0 s | 0.35 s |
| Starting after frame 1 | 0–200 m | 42 | 28 | 14 | 0.0 s | 0.31 s |
| Starting after frame 1 | 200–400 m | 127 | 47 | 80 | 0.20 s | 0.44 s |

The "starting after frame 1" split isolates vehicles entering the scene during the clip. The
median 0 s for the near band means the first predicted box appears on the same frame as the
first GT box in that track. The far band shows a 0.20 s median latency for new vehicles.
This split was computed post-hoc from saved predictions; no model or threshold was changed.

### Recall vs FA/frame curve

`analysis/step2/pr_curve.png` — ADD (final model) and CV pooled B+D (fold models on
held-out clips), with both thresholds marked.

---

## Limitations

- **Far-band data concentrated in one clip (A).** 88% of 200–400 m training boxes are
  top-down from clip A. The far-band CV result for fold A (held-out) uses only 86 training boxes.
- **64 near-duplicates in A–D.** Found after training; not removed. Slightly inflate TP counts.
- **ADD is 10.8 s (0.18 min).** FA/min rests on 54 frames at 5 fps. A single extra detection
  adds 5.6 FA/min — the numbers are extremely clip-length-sensitive.
- **Unreviewed region in ADD (y < 100 px).** Vehicles above the overpass are excluded from
  evaluation but may generate predictions above that line.
- **eval\_city vehicles are outside the training size range** (~2.25× the training maximum).
  The model correctly finds their centres but cannot estimate box extents accurately.

---

## Next steps

- Heavier scale augmentation (1.5× → 3×) to cover the eval\_city vehicle size range.
- Per-vehicle NMS to remove second-box FPs (would reduce ADD FA by ~40% at max\_f1).
- Knowledge distillation from YOLO26x on unlabelled drone footage.
- 5 fps pseudo-labels for train clips A, B, D using the frozen model.
- Longer eval clip (ADD is too short for stable FA/min estimates).

---

## Time spent and notes

Approximately **8 hours** total. CV took ~1.5 h on Apple M-series (MPS). Labelling ADD
(5 fps × 54 frames) took ~2 h including duplicate investigation. CV was interrupted by a
power outage during fold C; rerun from checkpoint, no settings changed.

---

## AI use

Claude (Anthropic Sonnet 4.6) assisted with planning, script authoring
(`vehdet/` package, `scripts/`), debugging, and documentation. All numeric results come
directly from the pipeline scripts. All decisions (thresholds, iteration, overpass Y,
dedup rule) were committed to `docs/decisions.md` before the eval run.
Codex was used for initial autocomplete on boilerplate sections of the scripts.
