import pandas as pd
import numpy as np
from src.config import NUM,CAT,FEATURES,DATA_RAW,DATA_PROCESSED,report
from sklearn.model_selection import train_test_split
from scipy.stats import skew,normaltest,kruskal

def remove_exact_duplicates(df): return df.drop_duplicates().copy()

def clean(raw):
    df=remove_exact_duplicates(raw)
    df["timestamp"]=pd.to_datetime(df["timestamp"],format="mixed",errors="coerce")
    df["order_value"]=pd.to_numeric(df["order_value"].astype(str).str.replace(r"(?i)INR|,","",regex=True).str.strip(),errors="coerce")
    for c in ["distance_km","rating","prep_minutes","promo","eta_minutes","cancelled"]:
        df[c]=pd.to_numeric(df[c],errors="coerce")
    for c in CAT:
        df[c]=df[c].astype("string").str.strip().str.title().replace("",pd.NA)
    df["hour"]=df.timestamp.dt.hour; df["weekday"]=df.timestamp.dt.dayofweek
    df.loc[df.order_value<=0,"order_value"]=np.nan
    df.loc[~df.rating.between(1,5),"rating"]=np.nan
    df.loc[df.prep_minutes<=0,"prep_minutes"]=np.nan
    df=df[df.distance_km.gt(0)&df.timestamp.notna()&df.eta_minutes.gt(0)&df.cancelled.isin([0,1])].copy()
    if df.order_id.duplicated().any(): raise ValueError("Conflicting order IDs: inspect source")
    return df

def audit():
    raw=pd.read_csv(DATA_RAW/"orders.csv")
    df=clean(raw)
    strata=df.city.fillna("Missing")+"|"+df.weather.fillna("Missing")
    if strata.value_counts().min()<2: raise ValueError("Insufficient city/weather stratum size")
    train,test=train_test_split(df,test_size=.2,random_state=42,stratify=strata)
    for name,part in [("clean_orders",df),("train",train),("test",test)]:
        part.to_csv(DATA_PROCESSED/f"{name}.csv",index=False)
    lines=["## Data cleaning","| Measure | Value |","|---|---:|",f"| Raw rows | {len(raw)} |",f"| Exact duplicates | {raw.duplicated().sum()} |",f"| Clean rows | {len(df)} |",f"| Training | {len(train)} |",f"| Held-out test | {len(test)} |","\n## Missingness","| Feature | Raw missing | Clean missing |","|---|---:|---:|"]
    for c in raw.columns: lines.append(f"| {c} | {raw[c].isna().sum()} | {df[c].isna().sum()} |")
    lines+=["\n## Descriptive statistics (training only)","| Feature | Mean | Median | SD | Skew | Normality p | IQR outliers |","|---|---:|---:|---:|---:|---:|---:|"]
    for c in NUM+["eta_minutes","cancelled"]:
        x=train[c].dropna(); q1,q3=x.quantile([.25,.75]); iqr=q3-q1
        lines.append(f"| {c} | {x.mean():.3f} | {x.median():.3f} | {x.std():.3f} | {skew(x):.3f} | {normaltest(x).pvalue:.3g} | {((x<q1-1.5*iqr)|(x>q3+1.5*iqr)).sum()} |")
    groups=[g.eta_minutes.to_numpy() for _,g in train.groupby("weather")]
    lines += ["\n## Correlation (Pearson, training only)","\n```",train[NUM+["eta_minutes","cancelled"]].corr().round(3).to_string(),"```",f"\nKruskal–Wallis test comparing ETA across weather: p={kruskal(*groups).pvalue:.4g}. Association is not causation.","\nDeterministic cleaning precedes split. Statistical imputation, encoding and scaling are fitted only on training folds in Part B. Missing values are retained here for that purpose."]
    report("part_a_audit.md","\n".join(lines))
    return train,test
