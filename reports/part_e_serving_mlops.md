# Part E Serving Mlops

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

## Release gates
{'distinct_order_ids': True, 'valid_targets': True, 'no_constant_features': True, 'eta_30_percent_improvement': True, 'ap_twice_positive_rate': True, 'valid_outputs': True, 'model_size': True}

Overall: PASS. ETA improvement: 70.51%.

## Drift on held-out split
{'distance_km': {'ks_statistic': 0.012920168067226956, 'ks_pvalue': 0.9058486258490663, 'psi': 0.0026185083569721535, 'flag': False}, 'order_value': {'ks_statistic': 0.013496913380744213, 'ks_pvalue': 0.8773378900601648, 'psi': 0.00242870859770945, 'flag': False}, 'hour': {'ks_statistic': 0.016911764705882293, 'ks_pvalue': 0.6436917057037368, 'psi': 0.008538332460264064, 'flag': False}, 'weekday': {'ks_statistic': 0.01659663865546218, 'ks_pvalue': 0.666883692329699, 'psi': 0.0029549340895603867, 'flag': False}, 'rating': {'ks_statistic': 0.016817581588379538, 'ks_pvalue': 0.6533013522419359, 'psi': 0.001702022969972095, 'flag': False}, 'prep_minutes': {'ks_statistic': 0.012488065966144934, 'ks_pvalue': 0.9266458296022999, 'psi': 0.002892645756465342, 'flag': False}, 'promo': {'ks_statistic': 0.003676470588235281, 'ks_pvalue': 1.0, 'psi': 0.0, 'flag': False}}

Injected distance shift: {'ks_statistic': 0.39065126050420174, 'ks_pvalue': 1.418406626377108e-260, 'psi': 0.7125878329494622, 'flag': True}. KS/PSI flag distribution shift; delayed ground truth is required for concept drift and actual retraining decisions.

## City fairness
| City | N | ETA MAE | AP | Recall | Flag rate |
|---|---:|---:|---:|---:|---:|
| Bengaluru | 524 | 2.952 | 0.355 | 0.590 | 0.294 |
| Delhi | 474 | 3.080 | 0.374 | 0.694 | 0.376 |
| Hyderabad | 481 | 3.090 | 0.276 | 0.653 | 0.418 |
| Kolkata | 416 | 2.837 | 0.433 | 0.695 | 0.286 |
| Mumbai | 485 | 2.953 | 0.310 | 0.571 | 0.324 |

Flag-rate differences may reflect base rates. No protected attributes available; city is only a geographic proxy. Use human review, never automatically cancel orders.

In-memory request telemetry reports p50/p95/p99, errors and last-100 risk flags via /info. It resets on restart. No raw requests or identifiers logged; audit-grade durable telemetry is out of scope.
