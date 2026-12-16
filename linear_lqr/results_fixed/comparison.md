# Old (paper) vs new (fixed solver) numbers

## Imitation (errors x 1e4)

| m | regime | teacher | metric | old (paper) | new | new / old |
|---|---|---|---|---|---|---|
| 10 | infinite | safe | unseen tasks (test) | 1262.87 ± 307.50 | 134.55 ± 20.76 (n=3) | 0.107 |
| 10 | infinite | safe | training | 1.40 ± 0.61 | 0.04 ± 0.01 (n=3) | 0.0276 |
| 10 | infinite | unsafe | unseen tasks (test) | 2.71 ± 0.86 | 0.90 ± 0.03 (n=3) | 0.334 |
| 10 | infinite | unsafe | training | 2.23 ± 0.79 | 0.66 ± 0.04 (n=3) | 0.296 |
| 10 | finite | safe | seen tasks (held-out states) | 2.26 ± 0.94 | 5.87 ± 6.70 (n=3) | 2.6 |
| 10 | finite | safe | unseen tasks | 3994.30 ± 665.29 | 1400.49 ± 95.45 (n=3) | 0.351 |
| 10 | finite | safe | training | 0.24 ± 0.07 | 4.87 ± 6.60 (n=3) | 20.3 |
| 10 | finite | unsafe | seen tasks (held-out states) | 0.36 ± 0.10 | 0.45 ± 0.03 (n=3) | 1.24 |
| 10 | finite | unsafe | unseen tasks | 31.77 ± 7.05 | 136.90 ± 16.06 (n=3) | 4.31 |
| 10 | finite | unsafe | training | 0.14 ± 0.04 | 0.14 ± 0.01 (n=3) | 0.985 |
| 15 | infinite | safe | unseen tasks (test) | 1352.92 ± 287.52 | 237.66 ± 101.85 (n=3) | 0.176 |
| 15 | infinite | safe | training | 32.85 ± 10.33 | 19.69 ± 7.97 (n=3) | 0.599 |
| 15 | infinite | unsafe | unseen tasks (test) | 16.00 ± 5.11 | 4.30 ± 2.00 (n=3) | 0.269 |
| 15 | infinite | unsafe | training | 14.99 ± 4.82 | 3.82 ± 1.80 (n=3) | 0.255 |
| 15 | finite | safe | seen tasks (held-out states) | 2.24 ± 0.61 | 5.46 ± 2.73 (n=3) | 2.44 |
| 15 | finite | safe | unseen tasks | 3909.22 ± 424.28 | 1567.44 ± 325.98 (n=3) | 0.401 |
| 15 | finite | safe | training | 1.27 ± 0.37 | 4.60 ± 2.46 (n=3) | 3.62 |
| 15 | finite | unsafe | seen tasks (held-out states) | 1.40 ± 0.53 | 5.11 ± 0.26 (n=3) | 3.65 |
| 15 | finite | unsafe | unseen tasks | 51.14 ± 18.32 | 123.09 ± 34.12 (n=3) | 2.41 |
| 15 | finite | unsafe | training | 1.12 ± 0.46 | 4.76 ± 0.29 (n=3) | 4.25 |
| 20 | infinite | safe | unseen tasks (test) | 1466.47 ± 275.15 | 393.73 ± 40.74 (n=3) | 0.268 |
| 20 | infinite | safe | training | 192.20 ± 27.79 | 67.16 ± 3.07 (n=3) | 0.349 |
| 20 | infinite | unsafe | unseen tasks (test) | 19.66 ± 3.76 | 7.84 ± 3.98 (n=3) | 0.399 |
| 20 | infinite | unsafe | training | 18.65 ± 3.38 | 7.44 ± 4.00 (n=3) | 0.399 |
| 20 | finite | safe | seen tasks (held-out states) | 0.75 ± 0.10 | 3.77 ± 0.45 (n=3) | 5.03 |
| 20 | finite | safe | unseen tasks | 4942.25 ± 623.64 | 2045.12 ± 78.49 (n=3) | 0.414 |
| 20 | finite | safe | training | 0.61 ± 0.07 | 3.50 ± 0.43 (n=3) | 5.74 |
| 20 | finite | unsafe | seen tasks (held-out states) | 0.65 ± 0.35 | 2.24 ± 0.30 (n=3) | 3.44 |
| 20 | finite | unsafe | unseen tasks | 139.08 ± 52.83 | 204.76 ± 5.01 (n=3) | 1.47 |
| 20 | finite | unsafe | training | 0.59 ± 0.34 | 2.11 ± 0.31 (n=3) | 3.58 |

## Lipschitz separation (Figures 1, 3, 4)

Estimate of L_unsafe: old = max(pairwise, Jacobian), new = pairwise.

| quantity | old | new |
|---|---|---|
| m=4: n_systems | 120 | 120 |
| m=4: n_ratio_gt_1 | 120 | 120 |
| m=4: n_infeasible | 0 | 0 |
| m=4: ratio min | 5.923 | 5.345 |
| m=4: ratio median | 45.65 | 31.88 |
| m=4: ratio max | 3418 | 575.2 |
| m=4: geometric-mean ratio at norm_A=0.1 | 715.1 | 201 |
| m=4: geometric-mean ratio at norm_A=0.3 | 77.5 | 45.7 |
| m=4: geometric-mean ratio at norm_A=0.5 | 24.01 | 18.22 |
| m=4: geometric-mean ratio at norm_A=0.7 | 16.61 | 13.22 |
| m=8: n_systems | 120 | 120 |
| m=8: n_ratio_gt_1 | 120 | 120 |
| m=8: n_infeasible | 0 | 0 |
| m=8: ratio min | 4.475 | 4.855 |
| m=8: ratio median | 24.53 | 18.82 |
| m=8: ratio max | 895.1 | 281.2 |
| m=8: geometric-mean ratio at norm_A=0.1 | 353.9 | 170.6 |
| m=8: geometric-mean ratio at norm_A=0.3 | 40.9 | 32.04 |
| m=8: geometric-mean ratio at norm_A=0.5 | 14.35 | 12.21 |
| m=8: geometric-mean ratio at norm_A=0.7 | 7.97 | 7.927 |
| all: n_systems | 240 | 240 |
| all: n_ratio_gt_1 | 240 | 240 |
| all: n_infeasible | 0 | 0 |
| all: ratio min | 4.475 | 4.855 |
| all: ratio median | 36.35 | 25.56 |
| all: ratio max | 3418 | 575.2 |
| all: geometric-mean ratio at norm_A=0.1 | 503.1 | 185.2 |
| all: geometric-mean ratio at norm_A=0.3 | 56.3 | 38.26 |
| all: geometric-mean ratio at norm_A=0.5 | 18.56 | 14.91 |
| all: geometric-mean ratio at norm_A=0.7 | 11.51 | 10.24 |

## Ratio vs generalization: ranges of the Lipschitz ratio (Table 8)

| m | old ranges | attainable (new) | new ranges |
|---|---|---|---|
| 10 | [[0, 10], [40, 50], [80, 90], [120, 130], [160, None]] | [2.22, 64.3] | [2.22, 2.95], [4.34, 5.48], [15.7, 23.1], [54.1, 64.3] |
| 15 | [[2.84, 3.21], [6.52, 9.03], [20.9, 34.5], [60.9, 110], [197, 230]] | [2.38, 64.9] | [2.38, 2.87], [4.36, 5.06], [15, 22.9], [53.4, 64.9] |
| 20 | [[2.05, 3.4], [5.63, 11.8], [14.8, 37.8], [46.3, 97.1], [173, 207]] | [2.33, 70.9] | [2.33, 2.48], [4.87, 4.91], [13, 14.1], [53.1, 70.9] |

## Ratio vs generalization: gap differences (Figures 2, 5, 6; x 1e4, new only)

Per bin: geometric mean of the systems' Lipschitz ratios, and exp(mean log) of the safe-minus-unsafe generalization gap over the bin's systems (per-system values in brackets).

| m | bin (norm A, norm B) | ratio | infinite sample | finite sample |
|---|---|---|---|---|
| 10 | (0.8, 1) | 2.53 | 49.99 [41.67, 47.62, 62.96] | 533.9 [459.9, 534.7, 619] |
| 10 | (0.5, 0.5) | 4.82 | 132.8 [118, 163.6, 121.2] | 1253 [1214, 1415, 1146] |
| 10 | (0.2, 0.25) | 19.7 | 353.1 [381.2, 393.7, 293.4] | 4227 [4108, 5845, 3145] |
| 10 | (0.1, 0.1) | 60.2 | 829.4 [810.8, 897.4, 784] | 1.761e+04 [1.344e+04, 4.249e+04, 9558] |
| 15 | (0.8, 1) | 2.67 | 57.1 [54.08, 86.34, 39.87] | 688.9 [589.6, 872.3, 635.7] |
| 15 | (0.5, 0.5) | 4.59 | 194.4 [153.6, 369.4, 129.4] | 1403 [1131, 1943, 1259] |
| 15 | (0.2, 0.25) | 17.9 | 898.2 [778.7, 1131, 822.9] | 4081 [3535, 5072, 3792] |
| 15 | (0.1, 0.1) | 58.8 | 1833 [2263, 1536, 1772] | 9242 [1.164e+04, 7847, 8645] |
| 20 | (0.8, 1) | 2.38 | 44.14 [51.98, 29.95, 55.26] | 924.3 [978.6, 803.7, 1004] |
| 20 | (0.5, 0.5) | 4.9 | 323.8 [356, 349.8, 272.7] | 1837 [1890, 1895, 1731] |
| 20 | (0.2, 0.25) | 13.7 | 824.7 [622.1, 986.5, 914] | 3102 [2532, 3472, 3396] |
| 20 | (0.1, 0.1) | 59.2 | 2787 [2736, 2546, 3107] | 8305 [8376, 7766, 8807] |
