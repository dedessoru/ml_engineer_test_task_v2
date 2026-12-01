# Evaluation on eval_city

frames=31, fps=1.0, duration=31.0 s. Thresholds were fixed on train-clip CV before this run.


## Threshold max_f1 = 0.22

Centre-distance matching (primary):
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200           93    93  1337   1.000   0.065   2587.7  0.187
200-400          0     0   384     nan   0.000    743.2    nan  n<30, noisy
all(0-400)      93    93  1721   1.000   0.051   3331.0  0.160
frames=31  minutes=0.52  ignored small GT=0
```
IoU >= 0.3 matching (comparison):
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200           93    16  1408   0.172   0.011   2725.2    nan
200-400          0     0   390     nan   0.000    754.8    nan  n<30, noisy
all(0-400)      93    16  1798   0.172   0.009   3480.0    nan
frames=31  minutes=0.52  ignored small GT=0
```
Time to first detection (s, GT tracks linked across frames):
```
{
 "0-200": {
  "tracks": 12,
  "detected": 12,
  "never": 0,
  "median_s": 0.0,
  "mean_s": 0.0
 },
 "200-400": {
  "tracks": 0,
  "detected": 0,
  "never": 0,
  "median_s": NaN,
  "mean_s": NaN
 }
}
```

## Threshold target_fa = 0.64

Centre-distance matching (primary):
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200           93     2    20   0.022   0.091     38.7  0.187
200-400          0     0     4     nan   0.000      7.7    nan  n<30, noisy
all(0-400)      93     2    24   0.022   0.077     46.5  0.160
frames=31  minutes=0.52  ignored small GT=0
```
IoU >= 0.3 matching (comparison):
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200           93     0    22   0.000   0.000     42.6    nan
200-400          0     0     4     nan   0.000      7.7    nan  n<30, noisy
all(0-400)      93     0    26   0.000   0.000     50.3    nan
frames=31  minutes=0.52  ignored small GT=0
```
Time to first detection (s, GT tracks linked across frames):
```
{
 "0-200": {
  "tracks": 12,
  "detected": 2,
  "never": 10,
  "median_s": 0.5,
  "mean_s": 0.5
 },
 "200-400": {
  "tracks": 0,
  "detected": 0,
  "never": 0,
  "median_s": NaN,
  "mean_s": NaN
 }
}
```

## Bonus mAP@0.5 (IoU)
```
{
 "0-200": 0.0005830100785604388,
 "200-400": NaN,
 "all(0-400)": 0.00045901327767559376
}
```