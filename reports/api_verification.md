# Api Verification

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

| Endpoint | HTTP status | p50 ms | p95 ms | p99 ms |
|---|---:|---:|---:|---:|
| GET / | 200 | 4.65 | 5.66 | 5.73 |
| GET /health | 200 | 4.28 | 4.65 | 5.15 |
| GET /info | 200 | 5.71 | 10.11 | 55.38 |
| POST /predict/eta | 200 | 25.15 | 31.27 | 32.69 |
| POST /predict/cancellation_risk | 200 | 13.20 | 14.38 | 14.41 |
| POST /support/answer | 200 | 11.40 | 13.22 | 14.44 |

20 timed in-process requests per endpoint after one warm-up. Includes TestClient overhead; not live-network latency or a production SLA.

| Artifact | Bytes |
|---|---:|
| cancellation_model.joblib | 2570 |
| customer_model.joblib | 375568 |
| drift_reference.joblib | 116374 |
| eta_model.joblib | 1811418 |
| recommendation_model.joblib | 659170 |
| triage_model.joblib | 18878 |
