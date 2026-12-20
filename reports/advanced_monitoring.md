# Advanced Monitoring

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

## Delayed-label monitoring
Earlier holdout window: {'n': 1190, 'eta_rmse': 3.8535646860485824, 'cancel_ap': 0.35817054363377826, 'cancel_prevalence': 0.14789915966386555, 'brier': 0.21118363867075998}

Later holdout window: {'n': 1190, 'eta_rmse': 3.730137994910384, 'cancel_ap': 0.3121681830969885, 'cancel_prevalence': 0.1546218487394958, 'brier': 0.21537867742065114}

Observed comparison: {'status': 'stable', 'eta_rmse_ratio': 0.968, 'ap_drop': 0.046, 'prevalence_change': 0.0067, 'reason': 'Heuristic monitoring thresholds: RMSE +25% or AP drop >0.08. Data drift/prevalence may explain degradation; concept drift is not proven.'}

Synthetic stress window: {'n': 1190, 'eta_rmse': 12.634893243115195, 'cancel_ap': 0.1719919604169796, 'cancel_prevalence': 0.1546218487394958, 'brier': 0.2525846955600843}

Stress comparison: {'status': 'review', 'eta_rmse_ratio': 3.2788, 'ap_drop': 0.1862, 'prevalence_change': 0.0067, 'reason': 'Heuristic monitoring thresholds: RMSE +25% or AP drop >0.08. Data drift/prevalence may explain degradation; concept drift is not proven.'}

The stress case adds 12 minutes to observed ETA and shuffles cancellation labels within the later window; it is deliberately simulated, not observed drift. No test rows used for training.

## City-wise fairness
| City | n | positive rate | flagged rate | TPR | FPR | ETA MAE |
|---|---:|---:|---:|---:|---:|---:|
| Bengaluru | 524 | 0.158 | 0.294 | 0.590 | 0.238 | 2.952 |
| Delhi | 474 | 0.131 | 0.376 | 0.694 | 0.328 | 3.080 |
| Hyderabad | 481 | 0.150 | 0.418 | 0.653 | 0.377 | 3.090 |
| Kolkata | 416 | 0.142 | 0.286 | 0.695 | 0.218 | 2.837 |
| Mumbai | 485 | 0.173 | 0.324 | 0.571 | 0.272 | 2.953 |

City flagged-rate gap: 0.132; equal-opportunity (TPR) gap: 0.123.

These gaps are descriptive, not fairness certification; city is geography rather than protected status. Class weighting means probabilities need calibration before treating them as literal risk estimates. Do not automatically cancel or deny service.

## Additional data gates
- train: complete imputed covariates = True; valid targets = True
- test: complete imputed covariates = True; valid targets = True
- Train/test order ID overlap: 0.
- Numeric feature pairs with Pearson absolute correlation >0.98: []. Correlation diagnostic, not proof of independence.

Keep retraining human-reviewed; compare prospective data and delayed labels, validate model, fairness and release gates before promotion.
