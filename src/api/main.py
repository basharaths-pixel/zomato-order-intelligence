from contextlib import asynccontextmanager
import json,os,time
import joblib, pandas as pd
from fastapi import FastAPI,HTTPException,Request
from pydantic import BaseModel,Field,ConfigDict
from src.config import *
from src.support.advanced import from_env
from src.support.assistant import mask
from mlops.monitoring import Monitor
from typing import Literal

class Order(BaseModel):
    model_config=ConfigDict(extra="forbid",allow_inf_nan=False)
    distance_km:float=Field(gt=0,le=100)
    order_value:float=Field(gt=0,le=100000)
    hour:int=Field(ge=0,le=23)
    weekday:int=Field(ge=0,le=6)
    rating:float=Field(ge=1,le=5)
    prep_minutes:float=Field(gt=0,le=180)
    promo:Literal[0,1]
    city: str=Field(min_length=1,max_length=50)
    weather: str=Field(min_length=1,max_length=30)
    restaurant_type:str=Field(min_length=1,max_length=50)
class Query(BaseModel):
    model_config=ConfigDict(extra="forbid")
    query:str=Field(min_length=1,max_length=1000)
def frame(o):
    d=o.model_dump()
    for c in CAT: d[c]=d[c].strip().title()
    return pd.DataFrame([d],columns=FEATURES)
@asynccontextmanager
async def lifespan(app):
    app.state.monitor=Monitor()
    app.state.loaded={}
    for key,path in [("eta","eta_model.joblib"),("cancel","cancellation_model.joblib"),("triage","triage_model.joblib")]:
        p=MODEL_DIR/path
        if p.exists(): app.state.loaded[key]=joblib.load(p)
    p=MODEL_DIR/"support_policies.json"
    if p.exists(): app.state.loaded["support"]=from_env(json.loads(p.read_text(encoding="utf-8")))
    yield
app=FastAPI(title=APP_NAME,version=APP_VERSION,lifespan=lifespan)
@app.middleware("http")
async def metrics(request:Request,call_next):
    t=time.perf_counter()
    allowed={"/","/health","/info","/predict/eta","/predict/cancellation_risk","/support/answer","/docs","/openapi.json","/redoc"}
    endpoint=request.url.path if request.url.path in allowed else "/other"
    try:
        response=await call_next(request)
    except Exception:
        request.app.state.monitor.record(endpoint,(time.perf_counter()-t)*1000,True); raise
    request.app.state.monitor.record(endpoint,(time.perf_counter()-t)*1000,response.status_code>=400)
    return response
def get(key):
    if key not in app.state.loaded: raise HTTPException(503,"Artifact unavailable; run training pipeline")
    return app.state.loaded[key]
@app.get("/")
def root(): return {"status":"success","message":APP_NAME,"version":APP_VERSION,"provenance":"synthetic demonstration"}
@app.get("/health")
def health():
    ready=all(k in app.state.loaded for k in ["eta","cancel","support"])
    return {"status":"healthy" if ready else "not_ready","ready":ready}
@app.get("/info")
def info(): return {"status":"success","version":APP_VERSION,"models_loaded":list(app.state.loaded),"features":FEATURES,"provenance":"synthetic-demo","retrieval_mode":getattr(app.state.loaded.get("support"),"mode",None),"monitoring":app.state.monitor.snapshot()}
@app.post("/predict/eta")
def predict_eta(o:Order):
    t=time.perf_counter(); result=max(.1,float(get("eta").predict(frame(o))[0]))
    return {"status":"success","eta_minutes":round(result,3),"model_version":CORE_MODEL_VERSION,"latency_ms":round((time.perf_counter()-t)*1000,3)}
@app.post("/predict/cancellation_risk")
def predict_cancel(o:Order):
    t=time.perf_counter(); c=get("cancel"); p=float(c["pipeline"].predict_proba(frame(o))[0,1]); flagged=p>=c["threshold"]
    app.state.monitor.flag(flagged)
    return {"status":"success","probability":p,"risk_flag":int(flagged),"threshold":c["threshold"],"model_version":CORE_MODEL_VERSION,"latency_ms":round((time.perf_counter()-t)*1000,3),"action":"human review only"}
@app.post("/support/answer")
def support(q:Query):
    t=time.perf_counter(); a=get("support").answer(q.query)
    a["status"]="success"; a["latency_ms"]=round((time.perf_counter()-t)*1000,3)
    if not a["refused"] and "triage" in app.state.loaded: a["category"]=str(app.state.loaded["triage"].predict([mask(q.query)])[0])
    return a
