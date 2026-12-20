import json
import joblib,numpy as np,pandas as pd
from src.config import *
from mlops.drift import compare
def evaluate():
    m=json.loads((MODEL_DIR/"metrics.json").read_text())
    data=pd.read_csv(DATA_PROCESSED/"test.csv")
    eta=joblib.load(MODEL_DIR/"eta_model.joblib").predict(data[FEATURES])
    c=joblib.load(MODEL_DIR/"cancellation_model.joblib"); prob=c["pipeline"].predict_proba(data[FEATURES])[:,1]
    improved=1-m["eta"]["rmse"]/m["eta"]["baseline_rmse"]
    gates={"distinct_order_ids":bool(data.order_id.is_unique),"valid_targets":bool(data.cancelled.isin([0,1]).all() and data.eta_minutes.gt(0).all()),"no_constant_features":bool(all(data[x].nunique()>1 for x in FEATURES)),"eta_30_percent_improvement":bool(improved>.30),"ap_twice_positive_rate":bool(m["cancellation"]["ap"]>=2*m["cancellation"]["positive_rate"]),"valid_outputs":bool(np.isfinite(eta).all() and (eta>0).all() and np.isfinite(prob).all() and ((prob>=0)&(prob<=1)).all()),"model_size":all(p.stat().st_size<25_000_000 for p in MODEL_DIR.iterdir() if p.suffix in [".joblib",".pt"])}
    ref=joblib.load(MODEL_DIR/"drift_reference.joblib")
    drift={name:compare(values,data[name].to_numpy()) for name,values in ref.items()}
    simulation=compare(ref["distance_km"],data.distance_km.to_numpy()*1.6)
    fairness="| City | N | ETA MAE | AP | Recall | Flag rate |\n|---|---:|---:|---:|---:|---:|\n"+"\n".join(f"| {f['city']} | {f['n']} | {f['eta_mae']:.3f} | {f['ap']:.3f} | {f['recall']:.3f} | {f['flag_rate']:.3f} |" for f in m["fairness"])
    report("part_e_serving_mlops.md",f"## Release gates\n{gates}\n\nOverall: {'PASS' if all(gates.values()) else 'FAIL — demonstration only; do not deploy operationally'}. ETA improvement: {improved:.2%}.\n\n## Drift on held-out split\n{drift}\n\nInjected distance shift: {simulation}. KS/PSI flag distribution shift; delayed ground truth is required for concept drift and actual retraining decisions.\n\n## City fairness\n{fairness}\n\nFlag-rate differences may reflect base rates. No protected attributes available; city is only a geographic proxy. Use human review, never automatically cancel orders.\n\nIn-memory request telemetry reports p50/p95/p99, errors and last-100 risk flags via /info. It resets on restart. No raw requests or identifiers logged; audit-grade durable telemetry is out of scope.")
    print("Release gates:",gates)
    return gates
