# Customer Churn Prediction & Retention Intelligence

An end-to-end **deep learning portfolio project** using the IBM Telco sample dataset. The project investigates controlled neural-network experiments, evaluates churn ranking on a held-out set, explains model predictions, and serves the frozen model through a browser dashboard and FastAPI.

> **Start here:** [Local setup](docs/LOCAL_SETUP_GUIDE.md) · [GitHub publishing](docs/GITHUB_GUIDE.md) · [Public deployment](docs/DEPLOYMENT_GUIDE.md) · [Project study guide](docs/PROJECT_GUIDE.md) · [Interview preparation](docs/INTERVIEW_GUIDE.md)
>
> **Live demo:** Deploy using the guide, then add your actual verified public URL here. No public site has been created automatically.

## Highlights

| Dataset | Model | Final ANN test metrics |
|---|---|---|
| 7,043 unique customers; 26.54% churn | 46 → 64 → 32 → 1; 5,121 trainable parameters | AP 0.6705 · ROC-AUC 0.8586 · F1 0.6327 · recall 66.19% |

The selected ANN uses Adam, dropout (0.2), L2 (0.001) and early stopping. The final classification threshold is 0.37, selected on validation data. Logistic regression is a benchmark and attains a higher test AP (0.6874); the project does not claim the neural network is universally superior.

![Validation comparison](reports/corrected/figures/validation_average_precision.png)

## Methodology

1. Audit the dataset for duplicates, invalid values and target-derived features. Exclude Churn Score and CLTV due to unverified availability before churn. Restore Total Charges (11 zero-tenure blanks imputed to zero).
2. Split data into stratified training (4,930), validation (1,056), and test (1,057). Fit numerical scaling and one-hot encoding on training only.
3. Train 12 neural networks under controlled configurations (scaling, optimizer, activation, weighting, stopping, clipping, regularization, combined model). Compare validation Average Precision and unweighted log loss; also train logistic regression as a benchmark.
4. Choose the ANN and threshold on validation; then evaluate on the held-out test set. Keep historical results separate from the audited corrected series.
5. Explain using grouped permutation importance and local train-reference perturbations. Provide retention-review suggestions, not causal intervention claims.
6. Export the same Keras dense weights, activations, scaler statistics and categories for lightweight NumPy inference. The deployed inference matches Keras on all 1,056 validation examples within 1.2e-7 probability error and 100% decision agreement.

![Held-out precision-recall](reports/corrected/figures/test_precision_recall.png)

## Run the application locally

**Zero-install option:** Open `docs/index.html` in your browser for the standalone, trained-model demo. Enable GitHub Pages using the `/docs` folder on `main` to publish it. The HTML demo is not a fake prediction mockup; it contains the final ANN weights. It was tested in Chromium. For batch scoring and more reports, use Streamlit below.

Use Python 3.12 in a virtual environment; from the project root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Open `http://localhost:8501`. Alternatively:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000
```

Open `http://127.0.0.1:8000` for a browser form or `http://127.0.0.1:8000/docs` for API documentation. The API exposes `/health`, `/schema`, `/predict`, `/predict/batch`, `/explain`. The Streamlit dashboard includes overview, individual and batch prediction, model performance and explainability. Use synthetic profiles only.

The lightweight deployment package does not require TensorFlow/Torch or the raw workbook. See [setup guide](docs/LOCAL_SETUP_GUIDE.md) for exact Windows commands and optional training dependencies. Training uses Keras 3 on Torch in the delivered run; TensorFlow `model.fit` is an alternative implementation. No external model is downloaded by the app.

## Project structure

```text
notebooks/          Original educational work and corrected walkthroughs
src/                Preprocessing, model building, training, evaluation, inference
models/corrected/   Trained models locally and portable public inference bundle
reports/corrected/  Actual experiment tables, curves, metrics, audit and parity
api/main.py         FastAPI service and browser form
streamlit_app.py    Interactive portfolio dashboard
app/                Standalone HTML template
docs/index.html     Zero-install browser model demo
tests/              Automated preprocessing, inference and API tests
docs/               Setup, methodology, findings, deployment and interview guides
```

## Reproduce training

Use an authorized copy of the IBM sample Excel file at `data/telco_churn.xlsx`. Install `requirements-torch.txt`, set `KERAS_BACKEND=torch`, run `python -m src.experiments --engine torch-fast`, then `python -m src.explainability`, then `python -m src.build_static_demo`. See the detailed [guide](docs/LOCAL_SETUP_GUIDE.md). Training reruns overwrite corrected artifacts; avoid retuning on the test results. The raw workbook and private original notebooks are included in the local replacement ZIP but intentionally ignored by Git, as redistribution permissions are not established. Source-only public notebooks are provided.

## Results and limitations

[Measured findings](docs/EXPERIMENT_FINDINGS.md) · [Validation experiment table](reports/corrected/experiment_results.csv) · [Test metrics](reports/corrected/test_metrics.csv) · [Inference parity](reports/corrected/inference_parity.json) · [Verification report](docs/VERIFICATION.md).

This is an educational sample-data project, not a production scoring or retention system. The split is not temporal, the remaining feature availability cannot be guaranteed, one seed was used and model calibration was not established. Explainability is associational, and retention actions are rule-based prompts. No real customer records should be uploaded to the public demo. Original historical notebooks retain all comments/notes; AI-assisted corrections and additions are documented separately. Public hosting and Windows environment compatibility must be verified by the user.
