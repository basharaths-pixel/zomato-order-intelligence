# Model Explainability

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

## Cancellation model
Background: 128 training records. Explanation sample: 128 held-out records. Attributions describe model outputs, not causal effects.

Exact linear interventional Shapley additive values: coefficient × (feature − empirical training mean). This computes the independent-feature interventional attribution in log-odds space without an extra package. Correlated inputs and one-hot features complicate interpretation.
Base log-odds -0.03925; maximum additive reconstruction error 4.44e-16.

| Transformed feature | Mean absolute log-odds contribution |
|---|---:|
| numeric__distance_km | 0.56546 |
| numeric__prep_minutes | 0.38598 |
| category__weather_Clear | 0.17890 |
| numeric__promo | 0.14445 |
| category__weather_Rain | 0.05477 |
| category__city_Delhi | 0.05453 |
| category__weather_Fog | 0.05435 |
| numeric__order_value | 0.02816 |
| numeric__rating | 0.02498 |
| category__city_Kolkata | 0.02215 |
| category__city_Hyderabad | 0.01920 |
| category__city_Bengaluru | 0.01802 |
| category__restaurant_type_Asian | 0.01446 |
| numeric__weekday | 0.01065 |
| category__restaurant_type_Cafe | 0.01018 |
| numeric__hour | 0.00885 |
| numeric__missingindicator_order_value | 0.00387 |
| category__restaurant_type_Indian | 0.00257 |
| category__missingindicator_weather_True | 0.00228 |
| numeric__missingindicator_rating | 0.00168 |

SHAP library linear attribution executed.
Max difference versus direct formula: 0.

## ETA model — SHAP library, prediction minutes
| Feature | Mean absolute contribution |
|---|---:|
| numeric__distance_km | 9.56273 |
| category__weather_Clear | 4.41717 |
| numeric__prep_minutes | 3.82191 |
| numeric__hour | 0.94959 |
| category__weather_Rain | 0.22524 |
| category__weather_Fog | 0.17456 |
| numeric__order_value | 0.06407 |
| numeric__rating | 0.05313 |
| numeric__weekday | 0.04216 |
| numeric__promo | 0.02049 |
| category__restaurant_type_Fast Food | 0.01628 |
| category__city_Delhi | 0.01223 |
| category__restaurant_type_Cafe | 0.01210 |
| category__restaurant_type_Indian | 0.01155 |
| category__city_Mumbai | 0.01006 |
| category__city_Bengaluru | 0.00922 |
| category__restaurant_type_Asian | 0.00870 |
| category__city_Hyderabad | 0.00826 |
| category__city_Kolkata | 0.00753 |
| numeric__missingindicator_order_value | 0.00000 |
