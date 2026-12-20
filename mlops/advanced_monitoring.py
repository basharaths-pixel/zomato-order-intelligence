"""Delayed-label performance drift and city fairness diagnostics (synthetic only)."""
import json,joblib
import numpy as np,pandas as pd
from sklearn.metrics import average_precision_score,mean_absolute_error,recall_score,brier_score_loss
from src.config import *
from src.models.training import rmse
def compare_delayed(reference,current):
    """Compare actual labeled windows; signals for investigation, not automatic retrain."""
    required={"eta_rmse","cancel_ap","cancel_prevalence","n"}
    if not required<=reference.keys() or not required<=current.keys() or min(reference["n"],current["n"])<100:
        return {"status":"insufficient labeled samples"}
    vals=[reference["eta_rmse"],current["eta_rmse"],reference["cancel_ap"],current["cancel_ap"],reference["cancel_prevalence"],current["cancel_prevalence"]]
    if not np.isfinite(vals).all(): return {"status":"invalid metrics"}
    base=reference["eta_rmse"]; ap=reference["cancel_ap"]
    eta_ratio=current["eta_rmse"]/max(base,1e-6)
    ap_drop=ap-current["cancel_ap"]
    return {"status":"review" if eta_ratio>1.25 or ap_drop>.08 else "stable",
            "eta_rmse_ratio":round(eta_ratio,4),"ap_drop":round(ap_drop,4),
            "prevalence_change":round(current["cancel_prevalence"]-reference["cancel_prevalence"],4),
            "reason":"Heuristic monitoring thresholds: RMSE +25% or AP drop >0.08. Data drift/prevalence may explain degradation; concept drift is not proven."}
def main():
    tr=pd.read_csv(DATA_PROCESSED/"train.csv"); te=pd.read_csv(DATA_PROCESSED/"test.csv").sort_values("timestamp").reset_index(drop=True)
    X=te[FEATURES]; eta=joblib.load(MODEL_DIR/"eta_model.joblib")
    c=joblib.load(MODEL_DIR/"cancellation_model.joblib")
    ev=eta.predict(X); p=c["pipeline"].predict_proba(X)[:,1]; flags=p>=c["threshold"]; y=te.cancelled.to_numpy(); t=te.eta_minutes.to_numpy()
    def eval_window(idx,eta_labels=t,cancel_labels=y):
        yy=cancel_labels[idx]
        return {"n":len(idx),"eta_rmse":rmse(eta_labels[idx],ev[idx]),
                "cancel_ap":float(average_precision_score(yy,p[idx])) if len(np.unique(yy))>1 else float("nan"),
                "cancel_prevalence":float(yy.mean()),"brier":float(brier_score_loss(yy,p[idx]))}
    first=np.arange(len(te)//2); second=np.arange(len(te)//2,len(te))
    reference=eval_window(first); later=eval_window(second)
    # Stress test simulates a new outcome relationship; does not alter the stored test data/artifact.
    rng=np.random.default_rng(42); fake_eta=t.copy(); fake_eta[second]+=12
    fake_cancel=y.copy(); fake_cancel[second]=rng.permutation(fake_cancel[second])
    stress=eval_window(second,fake_eta,fake_cancel)
    lines=["## Delayed-label monitoring",f"Earlier holdout window: {reference}",f"\nLater holdout window: {later}",f"\nObserved comparison: {compare_delayed(reference,later)}",f"\nSynthetic stress window: {stress}",f"\nStress comparison: {compare_delayed(reference,stress)}",
        "\nThe stress case adds 12 minutes to observed ETA and shuffles cancellation labels within the later window; it is deliberately simulated, not observed drift. No test rows used for training.",
        "\n## City-wise fairness","| City | n | positive rate | flagged rate | TPR | FPR | ETA MAE |","|---|---:|---:|---:|---:|---:|---:|"]
    tpr=[]; rates=[]
    for city,idx in te.groupby("city").indices.items():
        yy=y[idx]; ff=flags[idx]; positive=yy==1; negative=yy==0
        tp=float(ff[positive].mean()) if positive.any() else np.nan
        fp=float(ff[negative].mean()) if negative.any() else np.nan
        rate=ff.mean()
        lines.append(f"| {city} | {len(idx)} | {yy.mean():.3f} | {rate:.3f} | {tp:.3f} | {fp:.3f} | {mean_absolute_error(t[idx],ev[idx]):.3f} |")
        tpr.append(tp); rates.append(rate)
    lines += [f"\nCity flagged-rate gap: {max(rates)-min(rates):.3f}; equal-opportunity (TPR) gap: {np.nanmax(tpr)-np.nanmin(tpr):.3f}.",
        "\nThese gaps are descriptive, not fairness certification; city is geography rather than protected status. Class weighting means probabilities need calibration before treating them as literal risk estimates. Do not automatically cancel or deny service.",
        "\n## Additional data gates"]
    for split in ("train","test"):
        df=pd.read_csv(DATA_PROCESSED/f"{split}_imputed.csv")
        valid=bool(df[FEATURES].notna().all().all())
        lines.append(f"- {split}: complete imputed covariates = {valid}; valid targets = {bool(df.cancelled.isin([0,1]).all() and df.eta_minutes.gt(0).all())}")
    overlap=set(tr.order_id)&set(te.order_id)
    corr=tr[NUM].corr().abs()
    pairs=[(a,b,round(corr.loc[a,b],3)) for i,a in enumerate(NUM) for b in NUM[i+1:] if corr.loc[a,b]>.98]
    lines += [f"- Train/test order ID overlap: {len(overlap)}.",f"- Numeric feature pairs with Pearson absolute correlation >0.98: {pairs}. Correlation diagnostic, not proof of independence.",
        "\nKeep retraining human-reviewed; compare prospective data and delayed labels, validate model, fairness and release gates before promotion."]
    report("advanced_monitoring.md","\n".join(lines))
    print("Advanced monitoring report written")
if __name__=="__main__": main()
