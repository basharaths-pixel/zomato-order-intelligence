# Model card: OrderMind demonstration
- Intended use: educational prototype; assist ETA estimates and flag cancellation risk for human review.
- Source: independent synthetic dataset (generator seed 2026). Not instructor-provided data or real Zomato policies.
- Training: seed 42; 80/20 held-out split stratified by city and weather. Fold-local preprocessing; cancellation threshold tuned on validation only.
- See generated ETA, cancellation, customer, support and MLOps reports for actual evaluation.
- Limits: simulated relationships, random restaurant interactions, repeated ticket templates, no production telemetry or protected demographic data. Model performance cannot generalize to real customers from these experiments.
- Privacy: no identifiers in model prediction input; demo support returns policy excerpts and masks emails, phone-like strings and URLs.
- Human oversight: never automatically cancel or deny refunds. Escalate uncertain or unsafe support requests.
- Release: a failed gate is reported, not suppressed. An offline gate pass is not production approval.
- Security: trust only locally trained joblib/PyTorch artifacts; untrusted deserialization is unsafe.
