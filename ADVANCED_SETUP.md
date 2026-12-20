# OrderMind 2.1 — Advanced upgrade
**Synthetic educational demonstration.** The instructor's original data was unavailable. Your earlier neural artifacts are preserved. This update does not manufacture commit dates or evaluation metrics, and does not assert production readiness.

## 1. Install the compatible overlay
Stop Uvicorn (Ctrl+C). From PowerShell in the existing inner project root, ensure the current work is committed or backed up, then extract the advanced ZIP directly into that folder (no extra top-level directory). Do not remove .git, .venv, data or models.
```powershell
cd C:\Projects\zomato-order-intelligence\zomato-order-intelligence
git status
Expand-Archive -Path "$HOME\Downloads\ordermind-advanced-upgrade.zip" -DestinationPath "." -Force
Test-Path .\scripts\run_advanced.py
.\.venv\Scripts\python.exe -m scripts.run_advanced
```
This regenerates evaluated advanced reports and recommendation artifact, but does not retrain the core models or overwrite the previously trained neural challenger. If core artifacts are missing, run `python -m scripts.run_all` first. Use the virtual environment interpreter shown above.

## 2. Push the verified offline checkpoint before optional downloads
```powershell
git add .
git status
git commit -m "Add hybrid retrieval explainability and advanced monitoring"
git push origin main
```
Check that .venv, generated data, binaries and secrets are not staged. The ZIP includes only selected source/config and measured advanced reports; it does not include data/model files. Do not manufacture commits or dates.

## 3. Optional SHAP and XGBoost
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-explainability.txt
.\.venv\Scripts\python.exe -m scripts.part_b_explainability --shap
.\.venv\Scripts\python.exe -m scripts.part_b_xgboost
```
These require package installation. The offline run already computes exact additive linear attributions for a compatible deployed logistic model; actual SHAP package execution and XGBoost challenger reports are only produced after these commands succeed. The deployed models are not replaced by challengers.

## 4. Optional dense retrieval, Chroma and cross-encoder
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-rag.txt
.\.venv\Scripts\python.exe -m scripts.part_d_advanced_rag --dense --chroma --rerank
```
First run downloads open model weights; can take time and disk space. Chroma persists only fictional policy embeddings beneath models/chroma_db. If the install/download fails, keep the tested offline default. The model weights and cache are dependencies, not trained capstone artifacts.

## 5. Optional local Ollama generation and actual zero/few-shot triage
Install Ollama for Windows from its official site and launch it. Test in a fresh PowerShell:
```powershell
ollama --version
ollama pull qwen2.5:0.5b
ollama list
```
The 0.5B model is an example; hardware compatibility, model availability and download must be checked locally. If Ollama is already serving on localhost:11434, do not start another instance.
```powershell
$env:OLLAMA_MODEL = "qwen2.5:0.5b"
.\.venv\Scripts\python.exe -m scripts.part_d_advanced_rag --dense --chroma --rerank --ollama --llm-triage --triage-limit 12
```
If dense models are unavailable, omit --dense --chroma --rerank. The LLM can choose a policy and copy its text, strictly validated against retrieved policy IDs and full exact policy text; invalid or unavailable generation falls back to extractive policy text. This deliberately constrains generation to reduce hallucination. LLM triage has an explicit allowed label set, zero- and few-shot prompts, and reports actual sample size and failures. No user/customer records are sent to the local LLM. Runtime support endpoint uses the prior trained triage classifier for low latency; the zero/few-shot LLM triage is an evaluation script.

## 6. Launch and verify API
Offline mode (recommended for final reproducible demonstration):
```powershell
Remove-Item Env:ENABLE_MINILM,Env:ENABLE_CHROMA,Env:ENABLE_RERANKER,Env:ENABLE_OLLAMA -ErrorAction SilentlyContinue
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```
Use http://127.0.0.1:8001/docs. In browser execute GET /info to verify retrieval_mode. Six existing endpoints are retained.
Optional advanced mode, after successful package/model setup:
```powershell
$env:ENABLE_MINILM="1"
$env:ENABLE_CHROMA="1"
$env:ENABLE_RERANKER="1"
$env:ENABLE_OLLAMA="1"
.\.venv\Scripts\python.exe -m uvicorn src.api.main:app --host 127.0.0.1 --port 8001
```
Disable any unavailable optional flag before starting. Advanced startup may download models. Ollama latency is not guaranteed below 15 ms. Offline benchmark does not represent production SLA.

## 7. Docker (optional; requires Docker Desktop)
Install Docker Desktop from its official website, restart if prompted and wait for the engine to run. To build:
```powershell
docker version
docker build -t ordermind-demo .
docker run --rm -p 127.0.0.1:8001:8000 ordermind-demo
```
Docker trains the offline core/demo inside its image and runs the API non-root. The local build environment did not have Docker, so build/run is not verified here. Never include secrets or local model caches in build context. The default image excludes external LLM services and the optional neural dependencies to keep it reproducible and lightweight.

## 8. Final verification and commit
Run after optional steps. Keep the local neural evaluation report only if actually generated.
```powershell
.\.venv\Scripts\python.exe -m scripts.model_manifest
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m scripts.verify_demo
git add reports/
git status
git commit -m "Document measured advanced capstone evaluation results"
git push origin main
```
If git reports nothing to commit, do not create empty commits. Verify repository visibility based on the instructor's most recent instructions. In the README, state the synthetic provenance and optional components run/not run. The mandatory 8-day commit history is still not met if development was conducted over fewer genuine days.
