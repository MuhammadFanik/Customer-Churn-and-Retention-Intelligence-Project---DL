# Local setup — Windows / PyCharm

## 1. Replace safely
1. Close PyCharm and rename the original folder `Customer_Churn_Backup`.
2. Extract the delivered ZIP. Open the folder containing `README.md` in PyCharm using File → Open.
3. Keep the original folder and original interpreter until this version is verified.
4. In PyCharm settings, choose Python Interpreter → Add Local Interpreter → Virtualenv, using Python 3.12 (recommended for cloud parity). Alternatively use the PowerShell commands below from the project root. Do not copy the old virtualenv between folders.

## 2. Open the browser demo immediately (no installation)
Double-click `docs/index.html` in Windows Explorer. This standalone site uses the actual trained ANN weights in JavaScript; no Python, server or internet is required for the prediction form. To share it publicly, see GitHub Pages in the deployment guide. For CSV batch scoring and additional dashboards, use Streamlit below.

## 3. Run the delivered Python apps without retraining
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run streamlit_app.py
```
Open http://localhost:8501 in your browser. Use the synthetic profile or download the CSV template. Stop the server using Ctrl+C. The `.venv` direct executable avoids PowerShell activation restrictions.

In another terminal, from the project root:
```powershell
.\.venv\Scripts\python.exe -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```
Open http://127.0.0.1:8000 (interactive form), http://127.0.0.1:8000/docs (Swagger API), or http://127.0.0.1:8000/health (model readiness). In Swagger GET `/schema`, copy the `example` object into the `customer` field of POST `/predict`. No model training is needed for either app.

## 4. Optional full training environment
The delivered corrected models were trained on Keras 3 using its Torch backend and the explicit CPU training loop; TensorFlow was not available in the build environment. For matching training, use the Torch dependency file (downloads can be large):
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-torch.txt
$env:KERAS_BACKEND = 'torch'
.\.venv\Scripts\python.exe -m src.experiments --epochs 30 --seed 42 --engine torch-fast
.\.venv\Scripts\python.exe -m src.explainability
.\.venv\Scripts\python.exe -m pytest -q
```
For TensorFlow/Keras `model.fit` instead, preferably use a separate interpreter:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-train.txt
$env:KERAS_BACKEND = 'tensorflow'
.\.venv\Scripts\python.exe -m src.experiments --epochs 30 --seed 42 --engine keras-fit
.\.venv\Scripts\python.exe -m src.explainability
.\.venv\Scripts\python.exe -m pytest -q
```
After exporting, run `python -m src.build_static_demo` to refresh the standalone website. These commands overwrite corrected reports and weights; make a backup first. Different backend/hardware may yield different metrics. The test evaluation is for a frozen candidate; do not use it to iterate hyperparameters. Restart servers after regenerating artifacts. Use `python -m ...` from the project root, not `python src/experiments.py`. If the raw workbook is missing from a GitHub clone, supply an authorized copy at `data/telco_churn.xlsx` first. For inference-only tests, install pytest and httpx separately then run `python -m pytest tests/test_inference.py -q`.

## 5. Notebooks
- `1-eda.ipynb` and `4-dl_experiments.ipynb`: private historical work with every original note/comment retained. Their models are not the deployed ones. Don't rerun unless intentionally reproducing legacy behavior.
- `3-reference_model.ipynb`: corrected pipeline/reference.
- `2-experiments.ipynb`: Sections 7.1–7.9 read-only report walkthrough.
- `5-final_evaluation.ipynb`: frozen test metrics.
- `6-explainability.ipynb`: grouped permutation importance and local explanations.

Select the installed training interpreter as notebook kernel. The two historical notebooks import TensorFlow directly; use the TensorFlow environment if intentionally rerunning them. For report-only notebooks, model training is not required. If importing `src` fails, verify the project root and notebook kernel; do not rename `.ipynb` files to `.py`.

## Troubleshooting
- `py` not found: install Python 3.12 from python.org, reopen terminal, or use the interpreter path selected in PyCharm.
- Port occupied: Streamlit `--server.port 8502` or Uvicorn `--port 8001`.
- 503: confirm `models/corrected/final_metadata.json`, `inference_schema.json`, and `inference_weights.npz` exist.
- Unknown category / missing column: use `/schema` or the CSV template. Do not include identifiers or the target.
- `No module named streamlit`: install `requirements.txt` into the exact interpreter used to start the app.
