# Model Manifest

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

| Artifact | Bytes | SHA-256 | Status |
|---|---:|---|---|
| eta_model.joblib | 1811418 | `02cc7274329c0efe875f39d44967786d09c43e0e2fa3e9463fdc78d2f5d0c71b` | PASS |
| cancellation_model.joblib | 2570 | `e8bb2820362ccc7a66202dbf866f7564d645778347903782af0c9098252acfd3` | PASS |
| triage_model.joblib | 18878 | `d570aacbb120990c56cd943f0614d70e4aee250087667902340900961f0358f7` | PASS |
| customer_model.joblib | 375568 | `e070bc84c7d8a6ddecccddce7f5afd220a900a542c984e8f1fcd449e77b503aa` | PASS |
| recommendation_model.joblib | 659170 | `3623f00f35a14d8a583579275cda3475c4385803fdc6fa1349c5714897bd91a5` | PASS |
| recommendation_advanced.joblib | 502890 | `62fb87896645b88deb1ab57aa7c0efc41d772e931ded890213b2c9e1ce522822` | PASS |
| neural_challenger.pt | 8589 | `31b4a86f15ce5a37abbbac7338d14ba02e8015556b0bceb4ec5ae7f3671c6ebe` | PASS |
| neural_preprocessor.joblib | 2063 | `c8d3cd2a47001e9d88ecf8e24e9edd4b5881077e91ed381bfff84f0af0694c51` | PASS |

## Installed versions
- numpy: 2.5.5
- pandas: 2.3.3
- scikit-learn: 1.10.0
- fastapi: 0.168.3
- torch: 2.16.0+cpu
- sentence-transformers: not installed
- chromadb: not installed
- shap: not installed
- xgboost: not installed

Generated binaries are excluded from main by default; use documented regeneration commands. External pretrained model caches are dependencies, not capstone-trained model artifacts. The manifest records file existence, size and digest, not performance.
