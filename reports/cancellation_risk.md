# Cancellation Risk

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

## Training-CV average precision
{'logistic': 0.29172256434400956, 'random_forest': 0.25648672434338987, 'hist_gradient_boosting': 0.25297503776167923}

Selected: logistic. Validation-only F1 threshold: 0.5363.

## Held-out metrics
{'ap': 0.3321741561516722, 'precision': 0.28182941903584674, 'recall': 0.6333333333333333, 'f1': 0.3900769888793841, 'positive_rate': 0.15126050420168066}

Average precision is the PR-curve summary (not ROC-AUC). Class weighting used where supported; no oversampling of test data.

## Validation permutation importance
- distance_km: 0.10919
- prep_minutes: 0.06325
- weather: 0.05587
- promo: 0.00920
- restaurant_type: 0.00230
- rating: 0.00144
- city: 0.00125
- order_value: 0.00081
- hour: 0.00047
- weekday: -0.00070

SHAP not required for this lightweight demonstration; permutation importance is model-agnostic.
