"""Run from repository root: python -m scripts.run_all"""
import argparse, json
from src.config import DATA_RAW
from scripts.generate_demo import generate
from src.data.cleaning import audit
from src.models.training import train
from src.intelligence.customer import run
from src.support.assistant import train as support
from mlops.pipeline_gates import evaluate
def main():
    p=argparse.ArgumentParser(); p.add_argument("--neural",action="store_true"); args=p.parse_args()
    if not (DATA_RAW/"orders.csv").exists(): generate()
    expected=["orders.csv","customers.csv","restaurants.csv","interactions.csv","tickets.csv","anomaly_ground_truth.csv","help_center.json","golden_set.json"]
    if not all((DATA_RAW/name).is_file() for name in expected):
        raise SystemExit("Incomplete dataset. Use all eight synthetic demo files, or adapt the official schema separately.")
    if json.loads((DATA_RAW/"help_center.json").read_text(encoding="utf-8")).get("provenance")!="synthetic-demo":
        raise SystemExit("Refusing to treat unlabeled/official data as synthetic. Preserve official files separately.")
    audit(); train()
    if args.neural:
        from src.models.neural import train_neural
        train_neural()
    run(); support(); evaluate()
if __name__=="__main__": main()
