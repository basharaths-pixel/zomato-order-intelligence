# Part C Customer Intelligence

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

## K selection
(k, inertia, silhouette, Dunn)
[(2, 4416.733761657202, 0.4356782302948251, 0.02687987722613359), (3, 2340.312226888562, 0.5591509533634669, 0.05879450974343446), (4, 1596.8624106345658, 0.5901460309584797, 0.053381842226484406), (5, 1341.9965934727993, 0.6005439039925649, 0.0758661051931013), (6, 1170.4011117158161, 0.6047830611317114, 0.11487445405093978)]

Selected K=6 by silhouette.

Cluster profiles:
```
        monthly_orders       average_order_value       promo_share       late_night_share      
                  mean count                mean count        mean count             mean count
segment                                                                                        
0                3.009   804             354.259   804       0.221   804            0.091   804
1                8.051   564             425.823   564       0.577   564            0.150   564
2                5.054   317             653.507   317       0.137   317            0.646   317
3                8.083    48            1279.835    48       0.600    48            0.144    48
4                4.744    24            1952.644    24       0.129    24            0.686    24
5                3.037    43            1146.092    43       0.192    43            0.077    43
```

Use profiles to distinguish frequency, basket size, promo reliance and late-night behavior.

PCA explained variance: [0.4395051279933892, 0.36719304898895944].

Isolation Forest flags 120 customers; comparison with injected anomaly labels: {'precision': 0.7333333333333333, 'recall': 0.7333333333333333, 'f1': 0.7333333333333333}. Known anomaly count used as contamination assumption.

Hybrid item-item cosine/content similarity hit@10 on one held-out rating/user: 0.0172 (31/1800). This random interaction simulation has little preference structure; do not infer commercial performance.
