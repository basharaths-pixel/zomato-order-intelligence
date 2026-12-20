# Zomato Order Intelligence Platform

An end-to-end quick-commerce order intelligence capstone covering data quality,
ETA prediction, cancellation-risk prediction, customer intelligence, support
retrieval, and model serving.

> **Data provenance:** The official instructor-provided generator and datasets
> have not yet been supplied. Do not describe demo/synthetic data as official
> capstone data. The pipeline is designed to accept the official files when
> available.

## Status
- [x] Initial project structure
- [x] Python package and configuration scaffold
- [ ] Official data ingestion and audit
- [ ] ETA and cancellation models
- [ ] Customer intelligence
- [ ] Support assistant
- [ ] FastAPI serving and MLOps
- [ ] Evaluation reports and final verification

## Requirements
- Python 3.12 recommended
- Git
- Windows 11, macOS, or Linux

## Windows setup (PowerShell)
```powershell
py -0p
py -3.12 --version
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

If PowerShell blocks activation, run:
```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

If Python 3.12 is not installed, install it from https://www.python.org/downloads/
and select **Add python.exe to PATH**. Then reopen PowerShell.

## Create the Git repository
Create a new repository on GitHub. Until the instructor's latest submission
instructions are confirmed, choose visibility according to the rubric. Never
commit credentials, virtual environments, raw personal data, or large model
artifacts.

```powershell
git init
git branch -M main
git add .
git commit -m "Initialize project structure and engineering configuration"
git remote add origin https://github.com/YOUR-USERNAME/zomato-order-intelligence.git
git push -u origin main
```

Replace `YOUR-USERNAME` with your GitHub username.

## Project commands
```powershell
python scripts/check_environment.py
pytest
```

## Data placement
Place the instructor's original files in `data/raw/` once obtained. Expected
names may vary; confirm the exact names and schemas against the instructor's
materials before running the data pipeline.

## Reproducibility
Use random seed `42` for model experiments. Preserve the instructor's
generator seed (`2026`) if/when the official generator is provided.

## Integrity rules
- Never invent evaluation metrics.
- Never claim synthetic/demo records are official data.
- Fit imputers, encoders, scalers, and feature selection on training data only.
- Keep a record of data provenance and every cleaning decision.
- Do not manufacture historical Git commits. Commit meaningful work as it is done.
