from fastapi import FastAPI
from src.config import APP_NAME, APP_VERSION

app = FastAPI(title=APP_NAME, version=APP_VERSION)

@app.get("/")
def root():
    return {"status": "success", "message": APP_NAME, "version": APP_VERSION}

@app.get("/health")
def health():
    return {"status": "healthy"}

@app.get("/info")
def info():
    return {
        "status": "success",
        "app": APP_NAME,
        "version": APP_VERSION,
        "models_loaded": False,
        "note": "Prediction endpoints will be enabled after model training."
    }
