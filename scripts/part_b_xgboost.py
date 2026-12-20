"""Optional XGBoost challengers; no deployment changes, selection on training folds only."""
import json
import numpy as np,pandas as pd
from sklearn.model_selection import KFold,StratifiedKFold,cross_val_score,train_test_split
from src.config import *
from src.models.training import pipeline,rmse,classification,threshold_for,save
def main():
    from xgboost import XGBRegressor,XGBClassifier
    tr=pd.read_csv(DATA_PROCESSED/"train.csv"); te=pd.read_csv(DATA_PROCESSED/"test.csv")
    metrics=json.loads((MODEL_DIR/"metrics.json").read_text())
    st=metrics.get("imputation","median")
    X=tr[FEATURES]; T=te[FEATURES]
    r=XGBRegressor(n_estimators=150,max_depth=4,learning_rate=.07,subsample=.85,colsample_bytree=.85,random_state=42,n_jobs=2,objective="reg:squarederror")
    reg=pipeline(r,st)
    cv=-cross_val_score(reg,X,tr.eta_minutes,cv=KFold(3,shuffle=True,random_state=42),scoring="neg_root_mean_squared_error",n_jobs=1).mean()
    reg.fit(X,tr.eta_minutes); pred=np.maximum(.1,reg.predict(T))
    rm=rmse(te.eta_minutes,pred); save(reg,"xgb_eta_challenger.joblib")
    Xa,Xv,ya,yv=train_test_split(X,tr.cancelled,test_size=.22,random_state=42,stratify=tr.cancelled)
    # Use per-fold class weighting via fit sample weights not needed here; AP and threshold handle imbalance.
    c=XGBClassifier(n_estimators=120,max_depth=3,learning_rate=.05,subsample=.9,colsample_bytree=.9,random_state=42,n_jobs=2,eval_metric="logloss")
    clf=pipeline(c,st)
    cc=cross_val_score(clf,Xa,ya,cv=StratifiedKFold(3,shuffle=True,random_state=42),scoring="average_precision",n_jobs=1).mean()
    clf.fit(Xa,ya); t=threshold_for(yv,clf.predict_proba(Xv)[:,1]); m=classification(te.cancelled,clf.predict_proba(T)[:,1],t)
    save({"pipeline":clf,"threshold":t},"xgb_cancel_challenger.joblib")
    report("xgboost_challengers.md",f"ETA training CV RMSE: {cv:.4f}; held-out RMSE: {rm:.4f}; deployed model held-out RMSE: {metrics['eta']['rmse']:.4f}.\n\nCancellation training CV AP: {cc:.4f}; validation threshold {t:.4f}; held-out {m}; original model AP {metrics['cancellation']['ap']:.4f}.\n\nChallengers are not automatically deployed. Test metrics are diagnostic, not used to choose deployment.")
    print("XGBoost challenger reports generated.")
if __name__=="__main__": main()
