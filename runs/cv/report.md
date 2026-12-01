# Cross-validation report

Parameters: 324,197 (budget < 500,000); backbone mobilenetv3_small_050, neck/head 64/64 ch, stride 4.
Matching: center (centre distance < 0.5 x max GT side). GT and predictions below 6.0 px are ignored.
Chosen iteration count: **2500** (earliest evaluated iteration whose mean validation AP(0-400 m) over 4 folds is within 1% of the best).
Thresholds (pooled validation): max-F1 = 0.22, FA<= 30.0/min = 0.64


## Threshold max_f1 = 0.22

### Pooled validation
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200         2487  1486  2123   0.598   0.412   1355.1  0.443
200-400        728   274  1374   0.376   0.166    877.0  0.144
all(0-400)    3215  1760  3497   0.547   0.335   2232.1  0.346
frames=94  minutes=1.57  ignored small GT=42
```
### Fold: validate on A
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200          100    29   232   0.290   0.111    696.0  0.106
200-400        642   227    62   0.354   0.785    186.0  0.545
all(0-400)     742   256   294   0.345   0.465    882.0  0.345
frames=20  minutes=0.33  ignored small GT=0
```
### Fold: validate on B
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200          220   120   895   0.545   0.118   1678.1  0.210
200-400         64    41   334   0.641   0.109    626.2  0.384
all(0-400)     284   161  1229   0.567   0.116   2304.4  0.247
frames=32  minutes=0.53  ignored small GT=42
```
### Fold: validate on C
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200          421   377   213   0.895   0.639    751.8  0.818
200-400          8     3    53   0.375   0.054    187.1  0.065  n<30, noisy
all(0-400)     429   380   266   0.886   0.588    938.8  0.792
frames=17  minutes=0.28  ignored small GT=0
```
### Fold: validate on D
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200         1746   960   783   0.550   0.551   1879.2  0.529
200-400         14     3   925   0.214   0.003   2220.0  0.002  n<30, noisy
all(0-400)    1760   963  1708   0.547   0.361   4099.2  0.341
frames=25  minutes=0.42  ignored small GT=0
```

## Threshold target_fa = 0.64

### Pooled validation
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200         2487    67    16   0.027   0.807     10.2  0.443
200-400        728    18    29   0.025   0.383     18.5  0.144
all(0-400)    3215    85    45   0.026   0.654     28.7  0.346
frames=94  minutes=1.57  ignored small GT=42
```
### Fold: validate on A
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200          100     0     2   0.000   0.000      6.0  0.106
200-400        642    11     0   0.017   1.000      0.0  0.545
all(0-400)     742    11     2   0.015   0.846      6.0  0.345
frames=20  minutes=0.33  ignored small GT=0
```
### Fold: validate on B
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200          220    13     7   0.059   0.650     13.1  0.210
200-400         64     7     2   0.109   0.778      3.8  0.384
all(0-400)     284    20     9   0.070   0.690     16.9  0.247
frames=32  minutes=0.53  ignored small GT=42
```
### Fold: validate on C
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200          421    42     0   0.100   1.000      0.0  0.818
200-400          8     0     0   0.000     nan      0.0  0.065  n<30, noisy
all(0-400)     429    42     0   0.098   1.000      0.0  0.792
frames=17  minutes=0.28  ignored small GT=0
```
### Fold: validate on D
```
band            GT    TP    FP      DR    Prec   FA/min     AP
0-200         1746    12     7   0.007   0.632     16.8  0.529
200-400         14     0    27   0.000   0.000     64.8  0.002  n<30, noisy
all(0-400)    1760    12    34   0.007   0.261     81.6  0.341
frames=25  minutes=0.42  ignored small GT=0
```

## Bonus: AP@0.5 (standard IoU matching)
```
{
 "pooled": {
  "0-200": 0.0704181625724003,
  "200-400": 0.06676770268322993,
  "all(0-400)": 0.06695433698784058
 },
 "A": {
  "0-200": 0.0352476283063569,
  "200-400": 0.2771810217919933,
  "all(0-400)": 0.15386878068019008
 },
 "B": {
  "0-200": 0.15431581661255112,
  "200-400": 0.36835133994683117,
  "all(0-400)": 0.19941261834315532
 },
 "C": {
  "0-200": 0.1792297386493861,
  "200-400": 0.02441540638250587,
  "all(0-400)": 0.16760523437713468
 },
 "D": {
  "0-200": 0.042569716751215896,
  "200-400": 0.00014877309691921988,
  "all(0-400)": 0.021968671915290748
 }
}
```

Notes: 'n<30, noisy' marks bands with fewer than 30 GT boxes. A fold whose held-out clip holds most of the 200-400 m boxes leaves little far-band data for training (see far_band_source_boxes in each fold's log.jsonl).