# Rule 2: edits of auto labels for train clips A-D

Matching: greedy IoU; >= 0.7 unchanged, 0.3-0.7 adjusted. Imported conf (confirmed by the author): A 0.05, B-D 0.15;
these are also the variants needing the fewest edits.

| Clip | Likely start | Auto | Reviewed | Unchanged | Adjusted | Removed | Added |
|---|---|---|---|---|---|---|---|
| A | train_A_cvat.zip | 671 | 749 | 621 | 2 | 48 | 126 |
| B | train_B_cvat_conf015.zip | 222 | 353 | 222 | 0 | 0 | 131 |
| C | train_C_cvat_conf015.zip | 431 | 429 | 415 | 1 | 15 | 13 |
| D | train_D_cvat_conf015.zip | 1071 | 1761 | 958 | 9 | 104 | 794 |
| **all** | | **2395** | **3292** | **2216** | **12** | **167** | **1064** |

## All variants

| Clip / zip | Auto | Unchanged | Adjusted | Removed | Added |
|---|---|---|---|---|---|
| A/train_A_cvat.zip | 671 | 621 | 2 | 48 | 126 |
| A/train_A_cvat_conf015.zip | 472 | 467 | 1 | 4 | 281 |
| A/train_A_cvat_conf025.zip | 384 | 384 | 0 | 0 | 365 |
| B/train_B_cvat_conf005.zip | 428 | 246 | 21 | 161 | 86 |
| B/train_B_cvat_conf015.zip | 222 | 222 | 0 | 0 | 131 |
| B/train_B_cvat_conf025.zip | 167 | 167 | 0 | 0 | 186 |
| C/train_C_cvat_conf005.zip | 505 | 420 | 6 | 79 | 3 |
| C/train_C_cvat_conf015.zip | 431 | 415 | 1 | 15 | 13 |
| C/train_C_cvat_conf025.zip | 398 | 392 | 1 | 5 | 36 |
| D/train_D_cvat_conf005.zip | 2065 | 991 | 218 | 856 | 552 |
| D/train_D_cvat_conf015.zip | 1071 | 958 | 9 | 104 | 794 |
| D/train_D_cvat_conf025.zip | 693 | 636 | 6 | 51 | 1119 |
