# Part A Audit

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

## Data cleaning
| Measure | Value |
|---|---:|
| Raw rows | 12400 |
| Exact duplicates | 400 |
| Clean rows | 11900 |
| Training | 9520 |
| Held-out test | 2380 |

## Missingness
| Feature | Raw missing | Clean missing |
|---|---:|---:|
| order_id | 0 | 0 |
| customer_id | 0 | 0 |
| restaurant_id | 0 | 0 |
| timestamp | 0 | 0 |
| city | 0 | 0 |
| weather | 140 | 140 |
| restaurant_type | 0 | 0 |
| distance_km | 0 | 0 |
| order_value | 142 | 139 |
| rating | 147 | 139 |
| prep_minutes | 143 | 140 |
| promo | 0 | 0 |
| eta_minutes | 0 | 0 |
| cancelled | 0 | 0 |

## Descriptive statistics (training only)
| Feature | Mean | Median | SD | Skew | Normality p | IQR outliers |
|---|---:|---:|---:|---:|---:|---:|
| distance_km | 7.662 | 7.660 | 4.180 | 0.021 | 0 | 0 |
| order_value | 458.873 | 422.245 | 229.334 | 1.050 | 0 | 218 |
| hour | 11.486 | 11.000 | 6.938 | 0.001 | 0 | 0 |
| weekday | 3.019 | 3.000 | 2.003 | -0.019 | 0 | 0 |
| rating | 3.967 | 4.030 | 0.641 | -0.161 | 0 | 0 |
| prep_minutes | 15.451 | 15.100 | 4.394 | 0.043 | 0 | 0 |
| promo | 0.355 | 0.000 | 0.478 | 0.607 | 0 | 0 |
| eta_minutes | 44.386 | 44.350 | 12.806 | 0.049 | 6.68e-51 | 1 |
| cancelled | 0.136 | 0.000 | 0.343 | 2.118 | 0 | 1299 |

## Correlation (Pearson, training only)

```
              distance_km  order_value   hour  weekday  rating  prep_minutes  promo  eta_minutes  cancelled
distance_km         1.000        0.004 -0.004   -0.007  -0.004         0.007 -0.003        0.814      0.207
order_value         0.004        1.000  0.009   -0.004  -0.012        -0.027 -0.011       -0.007     -0.007
hour               -0.004        0.009  1.000   -0.003   0.015         0.002  0.006        0.068     -0.001
weekday            -0.007       -0.004 -0.003    1.000  -0.003        -0.004 -0.016       -0.008     -0.004
rating             -0.004       -0.012  0.015   -0.003   1.000        -0.041 -0.005       -0.022     -0.019
prep_minutes        0.007       -0.027  0.002   -0.004  -0.041         1.000  0.011        0.346      0.132
promo              -0.003       -0.011  0.006   -0.016  -0.005         0.011  1.000       -0.002      0.059
eta_minutes         0.814       -0.007  0.068   -0.008  -0.022         0.346 -0.002        1.000      0.250
cancelled           0.207       -0.007 -0.001   -0.004  -0.019         0.132  0.059        0.250      1.000
```

Kruskal–Wallis test comparing ETA across weather: p=2.591e-227. Association is not causation.

Deterministic cleaning precedes split. Statistical imputation, encoding and scaling are fitted only on training folds in Part B. Missing values are retained here for that purpose.
