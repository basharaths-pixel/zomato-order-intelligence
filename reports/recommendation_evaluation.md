# Recommendation Evaluation

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

Eligible users: 1719. One positive item (rating >=4) held out per user. Training interactions: 13176. Unseen candidates only; no held-out ratings used during training.

| Method | Hit@10 | MRR@10 | NDCG@10 | Catalog coverage |
|---|---:|---:|---:|---:|
| popularity | 0.0116 | 0.0025 | 0.0045 | 0.0200 |
| collaborative | 0.0128 | 0.0031 | 0.0053 | 0.9967 |
| content | 0.0151 | 0.0043 | 0.0068 | 0.4000 |
| hybrid | 0.0204 | 0.0045 | 0.0080 | 1.0000 |

Offline comparison uses the original random synthetic ratings. Fixed hybrid weights are specified in source; no test-driven tuning. Weak hit rates are expected and are not a reason to manipulate the dataset. Content uses city and restaurant type; collaborative uses mean-centered ratings and overlap shrinkage. Popularity uses a Bayesian prior. Cold-start returns popularity. Coverage is fraction of catalog recommended at least once. One positive holdout per user makes hit@10 equal recall@10.
