# Api Verification

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

| Endpoint | HTTP status | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|---:|
| GET / | 200 | 5.34 | 5.90 | 5.97 |
| GET /health | 200 | 5.21 | 9.18 | 46.32 |
| GET /info | 200 | 5.82 | 6.29 | 6.54 |
| POST /predict/eta | 200 | 20.96 | 25.75 | 26.26 |
| POST /predict/cancellation_risk | 200 | 13.58 | 14.59 | 15.22 |
| POST /support/answer | 200 | 11.11 | 12.21 | 12.64 |

20 timed in-process requests per endpoint after one warm-up. Includes TestClient overhead; not live-network latency or a production SLA.

| Artifact | Bytes |
|---|---:|
| cancellation_model.joblib | 2570 |
| customer_model.joblib | 375568 |
| drift_reference.joblib | 116374 |
| eta_model.joblib | 1811418 |
| neural_challenger.pt | 8589 |
| neural_preprocessor.joblib | 2063 |
| recommendation_advanced.joblib | 502890 |
| recommendation_model.joblib | 659170 |
| triage_model.joblib | 18878 |
