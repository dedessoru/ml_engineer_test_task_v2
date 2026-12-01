# TTFD Split: Tracks Starting After Frame 1

For the ADD evaluation clip (54 frames at 5 fps, 10.8 s), GT tracks were linked with
vehdet.metrics.link_gt_tracks. Tracks that begin in frame 1 (index 0) represent vehicles
already visible at clip start; their TTFD is 0 when the model fires immediately on frame 1,
which dominates the median.

## All tracks (original TTFD from metrics.json)

| Band | Tracks | Detected | Never | Median TTFD (s) | Mean TTFD (s) |
|---|---|---|---|---|---|
| 0–200 m | 69 | 55 | 14 | 0.00 | 0.17 |
| 200–400 m | 168 | 84 | 84 | 0.00 | 0.35 |

## Tracks starting after frame 1 (enter the field of view during the clip)

| Band | Tracks | Detected | Never | Median TTFD (s) | Mean TTFD (s) |
|---|---|---|---|---|---|
| 0–200 m | 42 | 28 | 14 | 0.00 | 0.31 |
| 200–400 m | 127 | 47 | 80 | 0.20 | 0.44 |

This split was added post-hoc after the eval run to clarify the TTFD distribution;
no model or threshold was changed. The original TTFD was dominated by frame-1 vehicles
(immediately detected → median 0 s). Vehicles entering after frame 1 show finite latency.
