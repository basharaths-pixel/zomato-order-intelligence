"""Optional PyTorch challenger. Install requirements-neural.txt before running."""
import numpy as np,pandas as pd
from src.config import *
from src.models.training import preprocessor,threshold_for,classification,save
from sklearn.model_selection import train_test_split

def train_neural():
    import torch
    from torch import nn
    torch.manual_seed(42); torch.set_num_threads(2)
    tr=pd.read_csv(DATA_PROCESSED/"train.csv"); te=pd.read_csv(DATA_PROCESSED/"test.csv")
    X,V,y,v=train_test_split(tr[FEATURES],tr.cancelled,test_size=.22,random_state=42,stratify=tr.cancelled)
    prep=preprocessor().fit(X)
    ten=lambda a:torch.tensor(np.asarray(a),dtype=torch.float32)
    x=ten(prep.transform(X)); vx=ten(prep.transform(V)); tx=ten(prep.transform(te[FEATURES])); Y=ten(y.to_numpy()).reshape(-1,1)
    model=nn.Sequential(nn.Linear(x.shape[1],32),nn.ReLU(),nn.Linear(32,16),nn.ReLU(),nn.Linear(16,1))
    loss=nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(len(y)-y.sum())/max(y.sum(),1)],dtype=torch.float32))
    opt=torch.optim.Adam(model.parameters(),lr=.001,weight_decay=.0001)
    loader=torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x,Y),batch_size=128,shuffle=True,generator=torch.Generator().manual_seed(42))
    for _ in range(25):
        model.train()
        for a,b in loader:
            opt.zero_grad(); l=loss(model(a),b); l.backward(); opt.step()
    model.eval()
    with torch.no_grad():
        vp=torch.sigmoid(model(vx)).numpy().ravel(); tp=torch.sigmoid(model(tx)).numpy().ravel()
    threshold=threshold_for(v,vp); m=classification(te.cancelled,tp,threshold)
    path=MODEL_DIR/"neural_challenger.pt"
    torch.save({"state_dict":model.state_dict(),"input_dim":x.shape[1],"threshold":threshold},path)
    assert path.stat().st_size<25_000_000
    save(prep,"neural_preprocessor.joblib")
    report("neural_challenger.md",f"Architecture {x.shape[1]} → 32 → 16 → 1; parameters {sum(p.numel() for p in model.parameters())}; bytes {path.stat().st_size}.\n\nValidation threshold {threshold:.4f}; held-out metrics {m}. Compare with cancellation_risk.md; neural model is a challenger, not automatically deployed.")
    print(m)
