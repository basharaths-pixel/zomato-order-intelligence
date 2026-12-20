"""Record exact local artifact sizes and SHA-256, without committing binaries."""
import hashlib,json
from importlib.metadata import version,PackageNotFoundError
from src.config import MODEL_DIR,REPORT_DIR,report
def main():
    names=["eta_model.joblib","cancellation_model.joblib","triage_model.joblib","customer_model.joblib","recommendation_model.joblib","recommendation_advanced.joblib","neural_challenger.pt","neural_preprocessor.joblib"]
    lines=["| Artifact | Bytes | SHA-256 | Status |","|---|---:|---|---|"]
    for name in names:
        path=MODEL_DIR/name
        if not path.is_file():
            lines.append(f"| {name} | — | — | Not produced on this machine |"); continue
        size=path.stat().st_size; sha=hashlib.sha256(path.read_bytes()).hexdigest()
        lines.append(f"| {name} | {size} | `{sha}` | {'PASS' if size<25_000_000 else 'FAIL >25 MB'} |")
    lines+=["\n## Installed versions"]
    for pkg in ["numpy","pandas","scikit-learn","fastapi","torch","sentence-transformers","chromadb","shap","xgboost"]:
        try: v=version(pkg)
        except PackageNotFoundError: v="not installed"
        lines.append(f"- {pkg}: {v}")
    lines+=["\nGenerated binaries are excluded from main by default; use documented regeneration commands. External pretrained model caches are dependencies, not capstone-trained model artifacts. The manifest records file existence, size and digest, not performance."]
    report("model_manifest.md","\n".join(lines))
    print("Model manifest updated")
if __name__=="__main__":main()
