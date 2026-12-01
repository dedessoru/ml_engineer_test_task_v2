# Appendix: Full Results Tables

All numbers from files in `runs/`. No numbers are hand-crafted.

---

## Cross-validation (leave-one-video-out on clips A–D)

Source: `runs/cv/report.md`, `runs/cv/cv_summary.json`.

### AP by iteration (mean over 4 folds, centre-distance matching, 0–400 m)

| Iter | Mean AP(0–400m) | Within 1% of best? |
|------|-----------------|---------------------|
| 500  | 0.391 | No |
| 1000 | 0.392 | No |
| 1500 | 0.415 | No |
| 2000 | 0.396 | No |
| **2500** | **0.431** | **Yes — chosen** |
| 3000 | 0.425 | No (0.431×0.99=0.427 > 0.425) |

### CV results at max\_f1 = 0.22

| Fold (held-out) | Band | GT | TP | FP | DR | Prec | FA/min | AP (centre) | AP@0.5-IoU |
|---|---|---|---|---|---|---|---|---|---|
| A | 0–200 m | 100 | 29 | 232 | 29% | 11% | 696 | 0.106 | 0.035 |
| A | 200–400 m | 642 | 227 | 62 | 35% | 79% | 186 | 0.545 | 0.277 |
| A | all | 742 | 256 | 294 | 35% | 47% | 882 | 0.345 | 0.154 |
| B | 0–200 m | 220 | 120 | 895 | 55% | 12% | 1678 | 0.210 | 0.154 |
| B | 200–400 m | 64 | 41 | 334 | 64% | 11% | 626 | 0.384 | 0.368 |
| B | all | 284 | 161 | 1229 | 57% | 12% | 2304 | 0.247 | 0.199 |
| C | 0–200 m | 421 | 377 | 213 | 90% | 64% | 752 | 0.818 | 0.179 |
| C | 200–400 m* | 8 | 3 | 53 | 38% | 5% | 187 | 0.065 | 0.024 |
| C | all | 429 | 380 | 266 | 89% | 59% | 939 | 0.792 | 0.168 |
| D | 0–200 m | 1746 | 960 | 783 | 55% | 55% | 1879 | 0.529 | 0.043 |
| D | 200–400 m* | 14 | 3 | 925 | 21% | 0.3% | 2220 | 0.002 | 0.000 |
| D | all | 1760 | 963 | 1708 | 55% | 36% | 4099 | 0.341 | 0.022 |
| **Pooled** | 0–200 m | 2487 | 1486 | 2123 | 60% | 41% | 1355 | 0.443 | 0.070 |
| **Pooled** | 200–400 m | 728 | 274 | 1374 | 38% | 17% | 877 | 0.144 | 0.067 |
| **Pooled** | **all** | **3215** | **1760** | **3497** | **55%** | **34%** | **2232** | **0.346** | **0.067** |

\* n<30, noisy.  
Frames: A=20, B=32 (42 small GT ignored), C=17, D=25. Total 94 frames, 1.57 min.

### CV results at target\_fa = 0.64

| Fold | Band | GT | TP | FP | DR | Prec | FA/min |
|---|---|---|---|---|---|---|---|
| A | 0–200 m | 100 | 0 | 2 | 0% | — | 6 |
| A | 200–400 m | 642 | 11 | 0 | 2% | 100% | 0 |
| A | all | 742 | 11 | 2 | 1% | 85% | 6 |
| B | 0–200 m | 220 | 13 | 7 | 6% | 65% | 13 |
| B | 200–400 m | 64 | 7 | 2 | 11% | 78% | 4 |
| B | all | 284 | 20 | 9 | 7% | 69% | 17 |
| C | 0–200 m | 421 | 42 | 0 | 10% | 100% | 0 |
| C | 200–400 m* | 8 | 0 | 0 | — | — | 0 |
| C | all | 429 | 42 | 0 | 10% | 100% | 0 |
| D | 0–200 m | 1746 | 12 | 7 | 1% | 63% | 17 |
| D | 200–400 m* | 14 | 0 | 27 | 0% | 0% | 65 |
| D | all | 1760 | 12 | 34 | 1% | 26% | 82 |
| **Pooled** | 0–200 m | 2487 | 67 | 16 | 3% | 81% | 10 |
| **Pooled** | 200–400 m | 728 | 18 | 29 | 2% | 38% | 19 |
| **Pooled** | **all** | **3215** | **85** | **45** | **3%** | **65%** | **29** |

\* n<30, noisy. Fold D 200–400 m band at target_fa exceeds 30/min because that band has
only 14 GT boxes and many FPs from other-sized objects.

---

## ADD evaluation (main eval clip)

Source: `runs/final/eval_ADD/metrics.json`.  
54 frames, 5 fps, 10.8 s (0.18 min). GT: `data/labels/ADD_reviewed/` (y ≥ 100 px only).  
443 small GT boxes (< 6 px) ignored.

### FA reported three ways

For clips at fps ≠ 1, `FA/min (formula)` = FP × 60 / N_frames differs from real time.

| Clip | Threshold | Band | FP | FA/frame | FA/min (real time) | FA/min (formula FP×60/N) |
|---|---|---|---|---|---|---|
| ADD | max\_f1 | all | 2704 | 50.1 | 15 022 | 3 004 |
| ADD | target\_fa | all | 13 | 0.24 | 72 | 14 |
| eval\_city | max\_f1 | all | 1721 | 55.5 | 3 331 | 3 331 |
| eval\_city | target\_fa | all | 20 | 0.6 | 39 | 39 |

ADD has 5 fps so FA/min (real time) = FA/min (formula) × 5. All tables in the README use
FA/min (real time). The formula column is provided for cross-study comparisons.

### ADD at max\_f1 = 0.22 (centre-distance matching)

| Band | GT | TP | FP | DR | Prec | FA/min | AP (centre) | AP@0.5-IoU |
|---|---|---|---|---|---|---|---|---|
| 0–200 m | 1334 | 1160 | 1907 | 87% | 38% | 10 594 | 0.765 | 0.554 |
| 200–400 m | 2847 | 1543 | 797 | 54% | 66% | 4 428 | 0.613 | 0.404 |
| **all** | **4181** | **2703** | **2704** | **65%** | **50%** | **15 022** | **0.630** | **0.441** |

### ADD at target\_fa = 0.64

| Band | GT | TP | FP | DR | Prec | FA/min |
|---|---|---|---|---|---|---|
| 0–200 m | 1334 | 275 | 12 | 21% | 96% | 67 |
| 200–400 m | 2847 | 351 | 1 | 12% | 100% | 6 |
| **all** | **4181** | **626** | **13** | **15%** | **98%** | **72** |

### ADD TTFD at max\_f1 = 0.22

| Split | Band | Tracks | Detected | Never | Median TTFD (s) | Mean TTFD (s) |
|---|---|---|---|---|---|---|
| All tracks | 0–200 m | 69 | 55 | 14 | 0.00 | 0.17 |
| All tracks | 200–400 m | 168 | 84 | 84 | 0.00 | 0.35 |
| Starting after frame 1 | 0–200 m | 42 | 28 | 14 | 0.00 | 0.31 |
| Starting after frame 1 | 200–400 m | 127 | 47 | 80 | 0.20 | 0.44 |

"Starting after frame 1" = tracks whose first GT box appears in frame ≥ 2 (vehicles entering
the scene during the clip). This split was added post-hoc for clarity; no model or threshold
was changed. Source: `analysis/step2/ttfd_after_frame1.md`.

---

## eval\_city evaluation (secondary clip, near-band only)

Source: `runs/final/eval_eval_city/metrics.json`.  
31 frames, 1 fps, 31 s (0.52 min). GT: `data/hand/eval_reviewed/`.  
0 GT boxes in 200–400 m band; that band is excluded (task rule 4).

### eval\_city at max\_f1 = 0.22

| Band | GT | TP | FP | DR (centre) | DR (IoU≥0.5) | Prec | FA/min | AP (centre) | AP@0.5-IoU |
|---|---|---|---|---|---|---|---|---|---|
| 0–200 m | 93 | 93 / 16 | 1337 / 1408 | **100%** | **17%** | 6% | 2588 | 0.187 | 0.001 |
| 200–400 m* | 0 | — | 384 | — | — | — | 743 | — | — |

DR column: centre-rule / IoU≥0.5. FA/min: real time (1 fps clip).  
\* 200–400 m: 0 GT boxes, FP count is uninformative.

### eval\_city at target\_fa = 0.64

| Band | GT | TP | FP | DR | Prec | FA/min |
|---|---|---|---|---|---|---|
| 0–200 m | 93 | 2 | 20 | 2% | 9% | 39 |

### Why centre rule DR = 100% but IoU DR = 17%

The model predicts boxes with a median size of 25 px; the eval_city GT vehicles have a
median size of 261 px (source: `analysis/step2/eval_city_sizes.md`). The largest vehicles
in training data (clip D at 1920 px) have a p90 side of 68.7 px; the effective maximum
after 1.5× scale augmentation is ~103 px. The eval_city median at 1920 px scale (~232 px) is 2.25× outside
the training maximum (~103 px).

The centre-distance rule finds every GT box because the predicted box, however small, can
have its centre within 0.5 × max(GT\_w, GT\_h) = 0.5 × ~300 = 150 px. The IoU ≥ 0.5 rule
requires a 50% overlap, which fails when the predicted box is 10% of the actual box area.
Both metrics are reported; IoU@0.5 is the honest size-accuracy metric for this clip.
