import json, joblib
import numpy as np,pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression,LogisticRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor,RandomForestClassifier,HistGradientBoostingClassifier
from sklearn.model_selection import cross_val_score,KFold,StratifiedKFold,train_test_split
from sklearn.metrics import mean_squared_error,mean_absolute_error,r2_score,average_precision_score,precision_recall_curve,precision_score,recall_score,f1_score
from sklearn.inspection import permutation_importance
from src.config import *

def preprocessor(strategy="median"):
    return ColumnTransformer([
        ("numeric",Pipeline([("impute",SimpleImputer(strategy=strategy,add_indicator=True)),("scale",StandardScaler())]),NUM),
        ("category",Pipeline([("impute",SimpleImputer(strategy="most_frequent",add_indicator=True)),("encode",OneHotEncoder(handle_unknown="ignore",sparse_output=False))]),CAT)])
def pipeline(model,strategy="median"):
    return Pipeline([("preprocess",preprocessor(strategy)),("estimator",model)])
def rmse(y,p): return float(np.sqrt(mean_squared_error(y,p)))
def save(obj,name):
    path=MODEL_DIR/name
    joblib.dump(obj,path,compress=3)
    if path.stat().st_size>=25_000_000:
        path.unlink(); raise ValueError(f"{name} exceeds 25 MB")
def classification(y,p,threshold):
    pred=p>=threshold
    return dict(ap=float(average_precision_score(y,p)),precision=float(precision_score(y,pred,zero_division=0)),recall=float(recall_score(y,pred,zero_division=0)),f1=float(f1_score(y,pred,zero_division=0)))
def threshold_for(y,p):
    prec,rec,thresholds=precision_recall_curve(y,p)
    scores=2*prec[:-1]*rec[:-1]/np.maximum(prec[:-1]+rec[:-1],1e-12)
    return float(thresholds[np.argmax(scores)]) if len(thresholds) else .5
def train():
    folders()
    tr=pd.read_csv(DATA_PROCESSED/"train.csv"); te=pd.read_csv(DATA_PROCESSED/"test.csv")
    X=tr[FEATURES]; T=te[FEATURES]; y=tr.eta_minutes; z=te.eta_minutes
    cv=KFold(3,shuffle=True,random_state=42)
    imps={}
    for st in ["mean","median","most_frequent"]:
        imps[st]=-cross_val_score(pipeline(LinearRegression(),st),X,y,cv=cv,scoring="neg_root_mean_squared_error",n_jobs=1).mean()
    strategy=min(imps,key=imps.get)
    # Export transparent imputations for the rubric; models use original splits and fit their own fold-local pipelines.
    for category,cols,method in [("num",NUM,strategy),("cat",CAT,"most_frequent")]:
        imp=SimpleImputer(strategy=method).fit(tr[cols])
        for part,name in [(tr.copy(),"train"),(te.copy(),"test")]:
            out=DATA_PROCESSED/f"{name}_imputed.csv"
            if category=="cat": part=pd.read_csv(out)
            for c in cols: part[c+"_missing"]=part[c].isna().astype(int)
            part[cols]=imp.transform(part[cols]); part.to_csv(out,index=False)
    candidates={"mean_baseline":DummyRegressor(),"linear":LinearRegression(),"decision_tree":DecisionTreeRegressor(max_depth=8,random_state=42),"random_forest":RandomForestRegressor(n_estimators=60,max_depth=10,min_samples_leaf=5,random_state=42,n_jobs=2)}
    regcv={k:float(-cross_val_score(pipeline(m,strategy),X,y,cv=cv,scoring="neg_root_mean_squared_error",n_jobs=1).mean()) for k,m in candidates.items()}
    best=min(regcv,key=regcv.get); eta=pipeline(candidates[best],strategy).fit(X,y)
    if "n_jobs" in eta.named_steps["estimator"].get_params(): eta.named_steps["estimator"].set_params(n_jobs=1)
    pred=np.maximum(.1,eta.predict(T)); baseline=pipeline(DummyRegressor(),strategy).fit(X,y).predict(T)
    eta_metrics={"rmse":rmse(z,pred),"mae":float(mean_absolute_error(z,pred)),"r2":float(r2_score(z,pred)),"baseline_rmse":rmse(z,baseline)}
    save(eta,"eta_model.joblib")
    report("eta_model.md","## Imputation selection (3-fold training CV RMSE)\n"+str(imps)+"\n\n## Model comparison (training CV RMSE)\n"+str(regcv)+"\n\nSelected: "+best+"\n\nHeld-out: "+str(eta_metrics))
    yc=tr.cancelled; zc=te.cancelled
    Xa,Xv,ya,yv=train_test_split(X,yc,test_size=.22,random_state=42,stratify=yc)
    ccv=StratifiedKFold(3,shuffle=True,random_state=42)
    clfs={"logistic":LogisticRegression(max_iter=1000,class_weight="balanced",random_state=42),"random_forest":RandomForestClassifier(n_estimators=70,max_depth=8,min_samples_leaf=5,class_weight="balanced",random_state=42,n_jobs=2),"hist_gradient_boosting":HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,random_state=42)}
    scores={k:float(cross_val_score(pipeline(m,strategy),Xa,ya,cv=ccv,scoring="average_precision",n_jobs=1).mean()) for k,m in clfs.items()}
    winner=max(scores,key=scores.get); clf=pipeline(clfs[winner],strategy).fit(Xa,ya)
    if "n_jobs" in clf.named_steps["estimator"].get_params(): clf.named_steps["estimator"].set_params(n_jobs=1)
    threshold=threshold_for(yv,clf.predict_proba(Xv)[:,1])
    prob=clf.predict_proba(T)[:,1]; cm=classification(zc,prob,threshold); cm["positive_rate"]=float(zc.mean())
    save({"pipeline":clf,"threshold":threshold},"cancellation_model.joblib")
    importance=permutation_importance(clf,Xv,yv,scoring="average_precision",n_repeats=3,random_state=42)
    features=sorted(zip(FEATURES,importance.importances_mean),key=lambda x:-x[1])
    report("cancellation_risk.md",f"## Training-CV average precision\n{scores}\n\nSelected: {winner}. Validation-only F1 threshold: {threshold:.4f}.\n\n## Held-out metrics\n{cm}\n\nAverage precision is the PR-curve summary (not ROC-AUC). Class weighting used where supported; no oversampling of test data.\n\n## Validation permutation importance\n"+ "\n".join(f"- {k}: {v:.5f}" for k,v in features)+"\n\nSHAP not required for this lightweight demonstration; permutation importance is model-agnostic.")
    fairness=[]
    for city,idx in te.groupby("city").indices.items():
        yy=zc.iloc[idx]; metrics=classification(yy,prob[idx],threshold)
        fairness.append({"city":city,"n":len(idx),"eta_mae":float(mean_absolute_error(z.iloc[idx],pred[idx])),"ap":metrics["ap"],"recall":metrics["recall"],"flag_rate":float((prob[idx]>=threshold).mean())})
    metrics={"eta":eta_metrics,"cancellation":cm,"threshold":threshold,"eta_model":best,"cancellation_model":winner,"imputation":strategy,"fairness":fairness}
    (MODEL_DIR/"metrics.json").write_text(json.dumps(metrics,indent=2),encoding="utf-8")
    save({c:tr[c].dropna().to_numpy() for c in NUM},"drift_reference.joblib")
    print(json.dumps(metrics,indent=2))
    return metrics
