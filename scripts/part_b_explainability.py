"""Exact interventional additive attributions for the deployed linear cancellation classifier.
Optional SHAP TreeExplainer for deployed ETA. No claim of causal importance.
"""
import argparse
import joblib
import numpy as np,pandas as pd
from src.config import DATA_PROCESSED,MODEL_DIR,FEATURES,report

def linear_contributions(model,background,points):
    weights=np.asarray(model.coef_).reshape(-1)
    mean=background.mean(axis=0)
    bias=float(np.asarray(model.intercept_).reshape(-1)[0]+mean@weights)
    contributions=(points-mean)*weights
    return bias,contributions

def top_table(names,values):
    means=np.abs(values).mean(axis=0)
    return "\n".join(f"| {names[i]} | {means[i]:.5f} |" for i in np.argsort(-means)[:20])

def main():
    p=argparse.ArgumentParser(); p.add_argument("--shap",action="store_true"); args=p.parse_args()
    tr=pd.read_csv(DATA_PROCESSED/"train.csv"); te=pd.read_csv(DATA_PROCESSED/"test.csv")
    background=tr[FEATURES].sample(min(128,len(tr)),random_state=42)
    sample=te[FEATURES].sample(min(128,len(te)),random_state=42)
    c=joblib.load(MODEL_DIR/"cancellation_model.joblib")["pipeline"]
    prep=c.named_steps["preprocess"]; model=c.named_steps["estimator"]
    names=prep.get_feature_names_out(); b=prep.transform(background); x=prep.transform(sample)
    lines=["## Cancellation model","Background: 128 training records. Explanation sample: 128 held-out records. Attributions describe model outputs, not causal effects."]
    if hasattr(model,"coef_") and model.coef_.shape[0]==1:
        base,phi=linear_contributions(model,b,x)
        error=float(np.max(np.abs(model.decision_function(x)-(base+phi.sum(axis=1)))))
        assert error<1e-8
        lines+=["\nExact linear interventional Shapley additive values: coefficient × (feature − empirical training mean). This computes the independent-feature interventional attribution in log-odds space without an extra package. Correlated inputs and one-hot features complicate interpretation.",
                f"Base log-odds {base:.5f}; maximum additive reconstruction error {error:.3g}.",
                "\n| Transformed feature | Mean absolute log-odds contribution |","|---|---:|",top_table(names,phi)]
    else:
        lines.append("Deployed classifier is not linear. Exact linear attribution not applicable. Run with --shap for generic permutation SHAP.")
    if args.shap:
        import shap
        # Interventional explanations, not feature dependence-aware.
        if hasattr(model,"coef_") and model.coef_.shape[0]==1:
            expl=shap.LinearExplainer(model,shap.maskers.Independent(b,max_samples=len(b)))
            vals=np.asarray(expl(x).values)
            lines+=["\nSHAP library linear attribution executed.",f"Max difference versus direct formula: {np.max(np.abs(vals-phi)):.6g}."]
        else:
            expl=shap.Explainer(lambda z:model.predict_proba(z)[:,1],b,algorithm="permutation",seed=42)
            vals=np.asarray(expl(x[:32],max_evals=2*x.shape[1]+1).values)
            lines+=["\nSHAP permutation attribution (probability space, 32 rows).","| Feature | Mean absolute contribution |","|---|---:|",top_table(names,vals)]
        eta=joblib.load(MODEL_DIR/"eta_model.joblib"); ep=eta.named_steps["preprocess"]; em=eta.named_steps["estimator"]
        eb=ep.transform(background); ex=ep.transform(sample[:64])
        if hasattr(em,"coef_"):
            ee=shap.LinearExplainer(em,eb); values=np.asarray(ee(ex).values)
        elif hasattr(em,"tree_") or hasattr(em,"estimators_"):
            ee=shap.TreeExplainer(em,data=eb,feature_perturbation="interventional"); values=np.asarray(ee(ex).values)
        else:
            ee=shap.Explainer(em.predict,eb,algorithm="permutation",seed=42); values=np.asarray(ee(ex[:32],max_evals=2*ex.shape[1]+1).values)
        lines+=["\n## ETA model — SHAP library, prediction minutes","| Feature | Mean absolute contribution |","|---|---:|",top_table(ep.get_feature_names_out(),values)]
    else: lines.append("\nSHAP package and ETA TreeSHAP not executed. Optional flag --shap runs both if installed.")
    report("model_explainability.md","\n".join(lines))
    print("Explainability report written")
if __name__=="__main__": main()
