"""Positive-relevance holdout evaluation with popularity, content, collaborative and hybrid models.
No synthetic interactions are replaced or silently manipulated.
"""
import numpy as np,pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import OneHotEncoder
from src.config import DATA_RAW,MODEL_DIR,report
from src.models.training import save

def build(inter,restaurants):
    res=restaurants.set_index("restaurant_id").sort_index()
    matrix=inter.pivot(index="customer_id",columns="restaurant_id",values="rating").reindex(columns=res.index).fillna(0)
    x=matrix.to_numpy(dtype=np.float32)
    observed=x>0
    means=np.sum(x,axis=1)/np.maximum(observed.sum(axis=1),1)
    centered=np.where(observed,x-means[:,None],0)
    item=cosine_similarity(centered.T)
    overlaps=observed.astype(np.float32).T@observed.astype(np.float32)
    item=np.maximum(item,0)*overlaps/(overlaps+10)
    np.fill_diagonal(item,0)
    attrs=OneHotEncoder(handle_unknown="ignore",sparse_output=False).fit_transform(res[["city","restaurant_type"]])
    content=cosine_similarity(attrs).astype(np.float32)
    ratings=inter.groupby("restaurant_id").rating.agg(["sum","count"]).reindex(res.index).fillna(0)
    prior=inter.rating.mean()
    pop=((ratings["sum"]+10*prior)/(ratings["count"]+10)).to_numpy()
    return {"ratings":matrix,"item":item.astype(np.float32),"content":content,"popularity":pop,"restaurant_ids":res.index.to_numpy()}
def scores(a,customer_id):
    pop=a["popularity"]
    def unit(v):
        return (v-v.min())/max(float(v.max()-v.min()),1e-9)
    if customer_id not in a["ratings"].index:
        return [unit(pop)]*3,np.zeros(len(pop),dtype=bool)
    r=a["ratings"].loc[customer_id].to_numpy(); seen=r>0
    if not seen.any(): return [unit(pop)]*3,seen
    liked=r>=4
    if not liked.any(): liked=seen
    weights=r[liked]/5
    collaborative=a["item"][:,liked]@weights
    content=a["content"][:,liked]@weights
    return [unit(collaborative),unit(content),unit(pop)],seen
WEIGHTS={"popularity":(0,0,1),"collaborative":(1,0,0),"content":(0,1,0),"hybrid":(.45,.35,.20)}
def recommend(a,customer_id,method="hybrid",k=10):
    vectors,seen=scores(a,customer_id)
    weight=WEIGHTS[method]
    value=sum(w*v for w,v in zip(weight,vectors)); value[seen]=-np.inf
    order=np.argsort(-value,kind="stable")
    return a["restaurant_ids"][order[np.isfinite(value[order])][:k]].tolist()
def metrics(a,held,method):
    hits=[]; rr=[]; ndcg=[]; catalog=set()
    for row in held.itertuples():
        top=recommend(a,row.customer_id,method,10); catalog.update(top)
        rank=top.index(row.restaurant_id)+1 if row.restaurant_id in top else None
        hits.append(rank is not None); rr.append(1/rank if rank else 0); ndcg.append(1/np.log2(rank+1) if rank else 0)
    return [np.mean(hits),np.mean(rr),np.mean(ndcg),len(catalog)/len(a["restaurant_ids"])]
def main():
    inter=pd.read_csv(DATA_RAW/"interactions.csv"); res=pd.read_csv(DATA_RAW/"restaurants.csv")
    inter=inter.drop_duplicates(["customer_id","restaurant_id"])
    # Hold out one liked item (rating>=4) per eligible user, leaving at least one other interaction.
    count=inter.groupby("customer_id").size()
    eligible=inter[(inter.rating>=4)&(inter.customer_id.map(count)>=2)]
    held=eligible.groupby("customer_id",group_keys=False).sample(n=1,random_state=42)
    train=inter.drop(held.index)
    assert len(held)>0
    assert not set(zip(train.customer_id,train.restaurant_id)) & set(zip(held.customer_id,held.restaurant_id))
    a=build(train,res)
    lines=[f"Eligible users: {len(held)}. One positive item (rating >=4) held out per user. Training interactions: {len(train)}. Unseen candidates only; no held-out ratings used during training.",
        "\n| Method | Hit@10 | MRR@10 | NDCG@10 | Catalog coverage |","|---|---:|---:|---:|---:|"]
    for name in WEIGHTS:
        m=metrics(a,held,name)
        lines.append("| "+name+" | "+" | ".join(f"{x:.4f}" for x in m)+" |")
    # For actual demo recommendations, use all currently observed interactions after evaluation.
    artifact=build(inter,res); save(artifact,"recommendation_advanced.joblib")
    lines+=["\nOffline comparison uses the original random synthetic ratings. Fixed hybrid weights are specified in source; no test-driven tuning. Weak hit rates are expected and are not a reason to manipulate the dataset. Content uses city and restaurant type; collaborative uses mean-centered ratings and overlap shrinkage. Popularity uses a Bayesian prior. Cold-start returns popularity. Coverage is fraction of catalog recommended at least once. One positive holdout per user makes hit@10 equal recall@10."]
    report("recommendation_evaluation.md","\n".join(lines))
    print("Advanced recommendation report created")
if __name__=="__main__": main()
