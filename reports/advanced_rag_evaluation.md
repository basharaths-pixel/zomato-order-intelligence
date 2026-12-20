# Advanced Rag Evaluation

**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**

## Evaluation on existing synthetic golden set plus additional refusal tests
The original golden set is small and has been inspected during development; comparisons are diagnostic, not independent generalization estimates.
| Engine | Hit@3 | MRR@3 | Correct citation across in-scope queries | Refusal accuracy | Exact policy grounding among answers |
|---|---:|---:|---:|---:|---:|
| Prior TF-IDF | 0.778 | 0.667 | 0.500 | 1.000 | 1.000 |
| Offline hybrid | 0.778 | 0.741 | 0.722 | 1.000 | 1.000 |

Generation counts:
- Prior TF-IDF: {'extractive': 27}
- Offline hybrid: {'extractive': 18, 'refusal': 9}

## Guardrails
Untrusted input screened; no SQL or record access; PII and URLs masked; generated outputs must match an exact retrieved policy and approved ID. Invalid LLM output falls back to a cited excerpt. Regex is not comprehensive moderation. No guarantee of support correctness or production safety.

LLM zero/few-shot triage not executed; invoke --llm-triage after local Ollama setup.
