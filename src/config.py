from pathlib import Path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports"
RANDOM_SEED = 42
APP_NAME = "OrderMind – Order Intelligence Demo"
APP_VERSION = "2.1.0"
CORE_MODEL_VERSION = "2.0.0"
NUM = ["distance_km","order_value","hour","weekday","rating","prep_minutes","promo"]
CAT = ["city","weather","restaurant_type"]
FEATURES = NUM + CAT
CITIES = ["Delhi","Mumbai","Bengaluru","Hyderabad","Kolkata"]
def folders():
    for p in (DATA_RAW,DATA_PROCESSED,MODEL_DIR,REPORT_DIR):
        p.mkdir(parents=True,exist_ok=True)
def report(name, body):
    REPORT_DIR.mkdir(exist_ok=True)
    (REPORT_DIR / name).write_text("# " + name.replace(".md","").replace("_"," ").title() + "\n\n**Provenance: locally generated synthetic demonstration data; not instructor or Zomato data.**\n\n"+body+"\n",encoding="utf-8")
