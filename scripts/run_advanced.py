"""Safe upgrade: preserves trained core models and user-generated neural artifacts."""
import json
from src.config import DATA_RAW,MODEL_DIR
from src.intelligence.advanced_recommender import main as recommendations
from mlops.advanced_monitoring import main as monitoring
import subprocess,sys

def main():
    p=DATA_RAW/"help_center.json"
    if not p.is_file() or json.loads(p.read_text(encoding="utf-8")).get("provenance")!="synthetic-demo":
        raise SystemExit("Missing or non-demo raw data. For this synthetic demo, run scripts.run_all first.")
    if not (MODEL_DIR/"eta_model.joblib").exists():
        raise SystemExit("Missing core artifacts. Run scripts.run_all first.")
    recommendations()
    monitoring()
    for module in ("scripts.part_b_explainability","scripts.part_d_advanced_rag","scripts.verify_demo","scripts.model_manifest"):
        subprocess.run([sys.executable,"-m",module],check=True)
    subprocess.run([sys.executable,"-m","unittest","discover","-s","tests","-v"],check=True)
    print("Advanced OFFLINE upgrade complete; optional SHAP/XGBoost/MiniLM/Chroma/Ollama require separate commands.")
if __name__=="__main__":main()
