# Eta Model

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

## Imputation selection (3-fold training CV RMSE)
{'mean': np.float64(3.850718475041841), 'median': np.float64(3.850718475041841), 'most_frequent': np.float64(3.850718475041841)}

## Model comparison (training CV RMSE)
{'mean_baseline': 12.804599550120983, 'linear': 3.850718475041841, 'decision_tree': 4.308362690036606, 'random_forest': 3.8360621357647866}

Selected: random_forest

Held-out: {'rmse': 3.7923535074301, 'mae': 2.985274548382916, 'r2': 0.9130100686538223, 'baseline_rmse': 12.861130435367082}
