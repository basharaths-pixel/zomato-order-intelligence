import numpy as np,pandas as pd
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import silhouette_score,precision_score,recall_score,f1_score
from sklearn.metrics.pairwise import cosine_similarity,euclidean_distances
from src.config import *
from src.models.training import save
BEHAVIOR=["monthly_orders","average_order_value","promo_share","late_night_share"]

def dunn(x,labels):
    distances=euclidean_distances(x)
    groups=[np.where(labels==c)[0] for c in np.unique(labels)]
    within=max(distances[np.ix_(a,a)].max() for a in groups)
    between=min(distances[np.ix_(a,b)].min() for i,a in enumerate(groups) for b in groups[i+1:])
    return float(between/max(within,1e-9))
def run():
    c=pd.read_csv(DATA_RAW/"customers.csv"); s=StandardScaler(); x=s.fit_transform(c[BEHAVIOR])
    comparison=[]; fits={}
    for k in range(2,7):
        model=KMeans(n_clusters=k,random_state=42,n_init=10).fit(x); fits[k]=model
        comparison.append((k,float(model.inertia_),float(silhouette_score(x,model.labels_)),dunn(x,model.labels_)))
    k=max(comparison,key=lambda a:a[2])[0]; km=fits[k]; c["segment"]=km.labels_
    pca=PCA(n_components=2).fit(x); c[["pc1","pc2"]]=pca.transform(x)
    iso=IsolationForest(n_estimators=100,contamination=120/1800,random_state=42).fit(x)
    c["anomaly"]=(iso.predict(x)==-1).astype(int)
    c.to_csv(DATA_PROCESSED/"customer_intelligence.csv",index=False)
    truth=pd.read_csv(DATA_RAW/"anomaly_ground_truth.csv"); joined=c.merge(truth,on="customer_id",validate="one_to_one")
    m={ "precision":precision_score(joined.is_anomaly,joined.anomaly),"recall":recall_score(joined.is_anomaly,joined.anomaly),"f1":f1_score(joined.is_anomaly,joined.anomaly)}
    save({"scaler":s,"clustering":km,"pca":pca,"anomaly_model":iso},"customer_model.joblib")
    inter=pd.read_csv(DATA_RAW/"interactions.csv"); res=pd.read_csv(DATA_RAW/"restaurants.csv").set_index("restaurant_id").sort_index()
    # One held-out interaction per user for top-k evaluation; no test ratings in similarity matrix.
    hold=inter.groupby("customer_id",group_keys=False).sample(n=1,random_state=42)
    train=inter.drop(hold.index)
    matrix=train.pivot(index="customer_id",columns="restaurant_id",values="rating").reindex(columns=res.index).fillna(0)
    sim=cosine_similarity(matrix.T)
    content=OneHotEncoder(handle_unknown="ignore",sparse_output=False).fit_transform(res[["city","restaurant_type"]])
    content_sim=cosine_similarity(content)
    popularity=train.groupby("restaurant_id").rating.mean().reindex(res.index).fillna(train.rating.mean()).to_numpy()
    artifact={"ratings":matrix,"similarity":sim.astype("float32"),"content_similarity":content_sim.astype("float32"),"popularity":popularity,"restaurant_ids":res.index.to_numpy()}
    hits=sum(int(row.restaurant_id in recommend(artifact,row.customer_id,10)) for row in hold.itertuples())
    save(artifact,"recommendation_model.joblib")
    profile=c.groupby("segment")[BEHAVIOR].agg(["mean","count"]).round(3)
    report("part_c_customer_intelligence.md",f"## K selection\n(k, inertia, silhouette, Dunn)\n{comparison}\n\nSelected K={k} by silhouette.\n\nCluster profiles:\n```\n{profile.to_string()}\n```\n\nUse profiles to distinguish frequency, basket size, promo reliance and late-night behavior.\n\nPCA explained variance: {pca.explained_variance_ratio_.tolist()}.\n\nIsolation Forest flags {c.anomaly.sum()} customers; comparison with injected anomaly labels: {m}. Known anomaly count used as contamination assumption.\n\nHybrid item-item cosine/content similarity hit@10 on one held-out rating/user: {hits/len(hold):.4f} ({hits}/{len(hold)}). This random interaction simulation has little preference structure; do not infer commercial performance.")
    print("Customer intelligence complete")
def recommend(a,customer_id,k=10):
    mat=a["ratings"]; ids=a["restaurant_ids"]
    if customer_id not in mat.index: return ids[np.argsort(-a["popularity"])[:k]].tolist()
    r=mat.loc[customer_id].to_numpy(); rated=r>0
    if not rated.any(): return ids[np.argsort(-a["popularity"])[:k]].tolist()
    sim=.7*a["similarity"]+.3*a["content_similarity"]
    scores=(sim[:,rated]@r[rated])/np.maximum(sim[:,rated].sum(axis=1),1e-9)
    scores[rated]=-np.inf
    return ids[np.argsort(-scores)[:k]].tolist()
