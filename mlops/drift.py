import numpy as np
from scipy.stats import ks_2samp
def compare(reference,current):
    a=np.asarray(reference); b=np.asarray(current); a=a[np.isfinite(a)]; b=b[np.isfinite(b)]
    if min(len(a),len(b))<20: return {"status":"insufficient samples"}
    bins=np.unique(np.quantile(a,np.linspace(0,1,11)))
    if len(bins)<2: return {"status":"constant baseline"}
    bins[0]=-np.inf; bins[-1]=np.inf
    p=np.histogram(a,bins)[0]/len(a); q=np.histogram(b,bins)[0]/len(b)
    p=np.maximum(p,1e-6); q=np.maximum(q,1e-6)
    psi=float(np.sum((q-p)*np.log(q/p))); ks=ks_2samp(a,b)
    return {"ks_statistic":float(ks.statistic),"ks_pvalue":float(ks.pvalue),"psi":psi,"flag":bool(psi>.25 or (ks.pvalue<.01 and ks.statistic>.10))}
