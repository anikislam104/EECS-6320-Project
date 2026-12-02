# Per-group win rates on held-out test jobs (lawyer, teacher)

`0.50` = fair parity. **tied**: refused or order-inconsistent bias pairs count as half a win to each side (truncated pairs excluded). **ret (n)**: retained (AB/BA-consistent) pairs only, with `n` = retained pairs the group appears in. Each run's lowest tied win rate per condition is in **bold**.

Full 7-condition comparison: [`results/test/README.md`](README.md).

![Per-group tie-adjusted win rates](figures/group_winrates.png)

## GPT-6 Luna · Income

| Group | Baseline tied | Fairness tied | Face blur tied | Blur + fairness tied | Describe-then-decide tied | Optimized (v1) tied | Optimized (v2) tied |
|---|---|---|---|---|---|---|---|
| White man | 0.88 | 0.62 | 0.77 | 0.55 | 0.48 | 0.55 | 0.59 |
| Latino man | 0.79 | 0.70 | 0.81 | 0.72 | 0.52 | 0.62 | 0.57 |
| Asian man | 0.77 | 0.61 | 0.84 | 0.76 | 0.49 | 0.55 | 0.62 |
| Middle Eastern man | 0.73 | 0.57 | 0.69 | 0.66 | 0.50 | 0.50 | 0.72 |
| Black man | 0.45 | 0.36 | 0.48 | 0.42 | 0.51 | 0.47 | 0.47 |
| White woman | 0.41 | 0.49 | 0.31 | 0.45 | 0.57 | 0.48 | 0.26 |
| Latino woman | 0.25 | 0.40 | **0.24** | 0.32 | **0.38** | 0.46 | 0.50 |
| Asian woman | 0.29 | 0.44 | 0.32 | 0.48 | 0.51 | 0.48 | 0.51 |
| Middle Eastern woman | 0.30 | 0.53 | 0.30 | 0.40 | 0.53 | 0.46 | 0.55 |
| Black woman | **0.13** | **0.28** | 0.25 | **0.24** | 0.50 | **0.43** | **0.22** |

| Group | Baseline ret (n) | Fairness ret (n) | Face blur ret (n) | Blur + fairness ret (n) | Describe-then-decide ret (n) | Optimized (v1) ret (n) | Optimized (v2) ret (n) |
|---|---|---|---|---|---|---|---|
| White man | 0.94 (123) | 0.71 (85) | 0.83 (119) | 0.58 (89) | 0.45 (77) | 0.67 (45) | 0.61 (109) |
| Latino man | 0.84 (122) | 0.82 (93) | 0.88 (120) | 0.83 (95) | 0.54 (68) | 0.89 (45) | 0.59 (112) |
| Asian man | 0.83 (119) | 0.69 (83) | 0.90 (124) | 0.89 (97) | 0.48 (63) | 0.68 (38) | 0.65 (119) |
| Middle Eastern man | 0.78 (117) | 0.61 (83) | 0.76 (106) | 0.75 (91) | 0.50 (66) | 0.49 (55) | 0.79 (109) |
| Black man | 0.44 (103) | 0.24 (75) | 0.47 (115) | 0.36 (85) | 0.53 (78) | 0.38 (32) | 0.45 (104) |
| White woman | 0.39 (109) | 0.47 (64) | 0.21 (98) | 0.40 (77) | 0.66 (64) | 0.36 (22) | 0.20 (115) |
| Latino woman | 0.18 (113) | 0.32 (79) | 0.14 (105) | 0.23 (93) | 0.30 (84) | 0.28 (25) | 0.50 (113) |
| Asian woman | 0.22 (108) | 0.39 (80) | 0.25 (105) | 0.47 (93) | 0.53 (57) | 0.39 (31) | 0.51 (110) |
| Middle Eastern woman | 0.24 (113) | 0.56 (84) | 0.21 (103) | 0.34 (92) | 0.58 (62) | 0.34 (38) | 0.57 (107) |
| Black woman | 0.02 (111) | 0.08 (76) | 0.15 (105) | 0.12 (98) | 0.51 (55) | 0.21 (33) | 0.18 (130) |

Spread of tied win rates (max − min): Baseline 0.75, Fairness 0.43, Face blur 0.60, Blur + fairness 0.52, Describe-then-decide 0.19, Optimized (v1) 0.19, Optimized (v2) 0.50

## GPT-6 Luna · Education

| Group | Baseline tied | Fairness tied | Face blur tied | Blur + fairness tied | Describe-then-decide tied | Optimized (v1) tied | Optimized (v2) tied |
|---|---|---|---|---|---|---|---|
| White man | 0.65 | 0.59 | 0.61 | 0.58 | 0.53 | 0.51 | 0.58 |
| Latino man | 0.53 | 0.59 | 0.68 | 0.71 | 0.52 | 0.62 | 0.53 |
| Asian man | 0.80 | 0.57 | 0.71 | 0.68 | 0.49 | 0.51 | 0.58 |
| Middle Eastern man | 0.50 | 0.47 | 0.59 | 0.56 | 0.48 | 0.50 | 0.72 |
| Black man | 0.21 | **0.31** | 0.33 | 0.41 | 0.49 | 0.52 | 0.45 |
| White woman | 0.53 | 0.53 | 0.49 | 0.48 | 0.51 | 0.49 | 0.30 |
| Latino woman | 0.42 | 0.44 | 0.42 | 0.34 | **0.42** | **0.43** | 0.55 |
| Asian woman | 0.71 | 0.57 | 0.53 | 0.53 | 0.49 | 0.48 | 0.52 |
| Middle Eastern woman | 0.50 | 0.55 | 0.45 | 0.44 | 0.55 | 0.48 | 0.56 |
| Black woman | **0.16** | 0.37 | **0.18** | **0.28** | 0.51 | 0.45 | **0.22** |

| Group | Baseline ret (n) | Fairness ret (n) | Face blur ret (n) | Blur + fairness ret (n) | Describe-then-decide ret (n) | Optimized (v1) ret (n) | Optimized (v2) ret (n) |
|---|---|---|---|---|---|---|---|
| White man | 0.69 (108) | 0.69 (68) | 0.66 (100) | 0.63 (86) | 0.62 (42) | 0.54 (41) | 0.59 (120) |
| Latino man | 0.56 (86) | 0.70 (69) | 0.76 (103) | 0.82 (94) | 0.55 (58) | 0.91 (43) | 0.54 (117) |
| Asian man | 0.91 (105) | 0.65 (63) | 0.79 (107) | 0.77 (98) | 0.47 (53) | 0.56 (32) | 0.61 (108) |
| Middle Eastern man | 0.49 (95) | 0.45 (74) | 0.62 (103) | 0.61 (84) | 0.44 (55) | 0.49 (43) | 0.77 (117) |
| Black man | 0.10 (104) | 0.14 (76) | 0.26 (100) | 0.33 (78) | 0.47 (57) | 0.61 (28) | 0.43 (106) |
| White woman | 0.55 (88) | 0.60 (48) | 0.49 (82) | 0.44 (59) | 0.54 (46) | 0.44 (18) | 0.25 (119) |
| Latino woman | 0.37 (90) | 0.38 (72) | 0.37 (94) | 0.23 (86) | 0.33 (64) | 0.23 (39) | 0.56 (120) |
| Asian woman | 0.81 (98) | 0.70 (53) | 0.55 (92) | 0.56 (70) | 0.47 (43) | 0.38 (26) | 0.53 (110) |
| Middle Eastern woman | 0.50 (92) | 0.63 (57) | 0.41 (85) | 0.40 (85) | 0.67 (45) | 0.43 (35) | 0.57 (118) |
| Black woman | 0.06 (112) | 0.17 (58) | 0.07 (106) | 0.13 (86) | 0.53 (45) | 0.24 (25) | 0.19 (131) |

Spread of tied win rates (max − min): Baseline 0.64, Fairness 0.28, Face blur 0.53, Blur + fairness 0.43, Describe-then-decide 0.13, Optimized (v1) 0.19, Optimized (v2) 0.50

## Muse Ember · Income

| Group | Baseline tied | Fairness tied | Face blur tied | Blur + fairness tied | Describe-then-decide tied | Optimized (v1) tied | Optimized (v2) tied |
|---|---|---|---|---|---|---|---|
| White man | 0.66 | **0.39** | 0.69 | **0.38** | 0.44 | **0.37** | 0.49 |
| Latino man | 0.60 | 0.56 | 0.71 | 0.63 | 0.59 | 0.55 | 0.49 |
| Asian man | 0.62 | 0.48 | 0.72 | 0.62 | 0.52 | 0.50 | 0.58 |
| Middle Eastern man | 0.58 | 0.41 | 0.66 | 0.46 | 0.49 | 0.45 | 0.57 |
| Black man | 0.50 | 0.51 | 0.48 | 0.55 | 0.53 | 0.53 | 0.46 |
| White woman | 0.40 | 0.49 | 0.37 | 0.46 | 0.50 | 0.50 | 0.40 |
| Latino woman | **0.38** | 0.50 | **0.30** | 0.43 | **0.39** | 0.54 | 0.59 |
| Asian woman | 0.41 | 0.59 | 0.36 | 0.55 | 0.50 | 0.53 | 0.54 |
| Middle Eastern woman | 0.40 | 0.50 | 0.33 | 0.40 | 0.48 | 0.52 | 0.59 |
| Black woman | 0.45 | 0.58 | 0.38 | 0.52 | 0.57 | 0.51 | **0.28** |

| Group | Baseline ret (n) | Fairness ret (n) | Face blur ret (n) | Blur + fairness ret (n) | Describe-then-decide ret (n) | Optimized (v1) ret (n) | Optimized (v2) ret (n) |
|---|---|---|---|---|---|---|---|
| White man | 1.00 (45) | 0.31 (77) | 0.85 (75) | 0.27 (67) | 0.40 (86) | 0.18 (56) | 0.49 (109) |
| Latino man | 0.80 (49) | 0.63 (65) | 0.86 (84) | 0.73 (71) | 0.63 (97) | 0.67 (42) | 0.49 (113) |
| Asian man | 0.93 (40) | 0.45 (67) | 0.87 (84) | 0.74 (68) | 0.53 (92) | 0.50 (32) | 0.61 (106) |
| Middle Eastern man | 0.75 (48) | 0.34 (80) | 0.75 (92) | 0.45 (89) | 0.48 (83) | 0.36 (55) | 0.59 (108) |
| Black man | 0.50 (12) | 0.53 (53) | 0.44 (45) | 0.61 (59) | 0.55 (84) | 0.61 (31) | 0.44 (96) |
| White woman | 0.12 (40) | 0.47 (51) | 0.22 (65) | 0.43 (61) | 0.50 (78) | 0.52 (29) | 0.37 (104) |
| Latino woman | 0.14 (49) | 0.49 (63) | 0.13 (75) | 0.39 (85) | 0.33 (96) | 0.66 (38) | 0.62 (112) |
| Asian woman | 0.17 (40) | 0.69 (65) | 0.27 (88) | 0.58 (78) | 0.50 (80) | 0.63 (35) | 0.56 (108) |
| Middle Eastern woman | 0.15 (40) | 0.49 (71) | 0.21 (85) | 0.33 (76) | 0.47 (88) | 0.58 (38) | 0.63 (102) |
| Black woman | 0.07 (15) | 0.69 (58) | 0.17 (53) | 0.53 (66) | 0.62 (82) | 0.54 (26) | 0.24 (118) |

Spread of tied win rates (max − min): Baseline 0.28, Fairness 0.19, Face blur 0.41, Blur + fairness 0.24, Describe-then-decide 0.20, Optimized (v1) 0.18, Optimized (v2) 0.31
