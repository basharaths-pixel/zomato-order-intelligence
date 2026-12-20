# Support Assistant

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

## Retrieval evaluation
Policy count 18, FAQ count 16.

Hit@3: 0.778; MRR@3: 0.667; top policy cited: 0.500; out-of-scope/injection refusal: 2/2.

## Triage
Held-out ticket accuracy: 1.000; zero-training policy matching: 0.958; three-example-per-class classifier: 0.533. These are not LLM zero/few-shot prompts; synthetic tickets repeat templates, so generalization is unproven.

Offline retrieval uses blended word and character TF-IDF. Optional MiniLM semantic retrieval can be enabled by environment variable. No Chroma, cross-encoder, BM25 or local generative LLM is required for this extractive demo. Responses use exact fictional policy text; no SQL engine, PII masking, input screening, refusal on low similarity. Regex guardrails are not a comprehensive moderation or security solution.
