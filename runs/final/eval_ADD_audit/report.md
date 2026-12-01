# Evaluation on ADD_audit

frames=54, fps=5.0, duration=10.8 s. Thresholds were fixed on train-clip CV before this run.


## Threshold max_f1 = 0.22

Centre-distance matching (primary):
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200         1334  1160  1907   0.870   0.378  10594.4  0.765
200-400       2847  1543   797   0.542   0.659   4427.8  0.613
all(0-400)    4181  2703  2704   0.646   0.500  15022.2  0.630
frames=54  minutes=0.18  ignored small GT=443
```
IoU >= 0.3 matching (comparison):
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200         1334  1142  1974   0.856   0.366  10966.7    nan
200-400       2847  1492   802   0.524   0.650   4455.6    nan
all(0-400)    4181  2634  2776   0.630   0.487  15422.2    nan
frames=54  minutes=0.18  ignored small GT=443
```
Time to first detection (s, GT tracks linked across frames):
```
{
 "0-200": {
  "tracks": 69,
  "detected": 55,
  "never": 14,
  "median_s": 0.0,
  "mean_s": 0.17454545454545456
 },
 "200-400": {
  "tracks": 168,
  "detected": 84,
  "never": 84,
  "median_s": 0.0,
  "mean_s": 0.35476190476190483
 }
}
```

## Threshold target_fa = 0.64

Centre-distance matching (primary):
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200         1334   275    12   0.206   0.958     66.7  0.765
200-400       2847   351     1   0.123   0.997      5.6  0.613
all(0-400)    4181   626    13   0.150   0.980     72.2  0.630
frames=54  minutes=0.18  ignored small GT=443
```
IoU >= 0.3 matching (comparison):
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200         1334   275    14   0.206   0.952     77.8    nan
200-400       2847   349     1   0.123   0.997      5.6    nan
all(0-400)    4181   624    15   0.149   0.977     83.3    nan
frames=54  minutes=0.18  ignored small GT=443
```
Time to first detection (s, GT tracks linked across frames):
```
{
 "0-200": {
  "tracks": 69,
  "detected": 27,
  "never": 42,
  "median_s": 0.4,
  "mean_s": 1.0740740740740742
 },
 "200-400": {
  "tracks": 168,
  "detected": 22,
  "never": 146,
  "median_s": 0.4000000000000002,
  "mean_s": 1.281818181818182
 }
}
```

## Bonus mAP@0.5 (IoU)
```
{
 "0-200": 0.5542351355328412,
 "200-400": 0.40419342462001184,
 "all(0-400)": 0.44110383216153776
}
```