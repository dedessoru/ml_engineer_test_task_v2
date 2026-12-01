# eval_city Box Size Analysis

## Why IoU numbers differ from centre-rule numbers

eval_city metric at max_f1=0.22, centre rule: DR=100% (93/93 GT matched).
eval_city metric at max_f1=0.22, IoU>=0.5:    DR=17% (16/93 GT matched).

The model fires densely (1721 FPs) and can centre-match every GT box, but the
predicted boxes are much smaller than the actual vehicles because those vehicle
sizes were not seen during training.

## Box size statistics

Sizes below are at the original eval_city frame resolution (2160 px wide).
At the 1920 px target width used by the detector: GT median ≈ 232 px, pred median ≈ 22 px.
Training statistics are at the 1920 px scale (all clips normalised to target_width).

| Metric | eval_city GT (orig 2160 px) | eval_city predicted (orig 2160 px) | Train clip D at 1920 px |
|---|---|---|---|
| Median | 261 px | 25 px | 28.6 px |
| p90 | 312 px | — | 68.7 px |
| Largest in training (p90 × 1.5× aug) | — | — | ~103 px |

At the shared 1920 px scale: GT median ≈ 232 px vs training max ≈ 103 px. The eval_city
GT median is **2.25× the training maximum**. The model has never seen a vehicle this large
during training (even with scale augmentation) and predicts a small anchor near the
vehicle's hottest activation point, which happens to pass the centre-distance match test
(the threshold is 0.5 × max(GT\_w, GT\_h) ≈ 150 px — easily satisfied by any box near the
vehicle centre).

The centre-rule correctly detects all 93 GT boxes; IoU >= 0.5 is the honest size-accuracy
metric and shows DR = 17%.
