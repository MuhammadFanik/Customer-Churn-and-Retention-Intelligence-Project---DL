# Start here — completed replacement project

1. Rename your existing PyCharm folder to `Customer_Churn_Backup`; do not delete it yet.
2. Extract this ZIP and open the folder containing `README.md` in PyCharm.
3. **Open `docs/index.html` by double-clicking it in File Explorer.** The ANN demo works in the browser without installing anything. The displayed profile is synthetic.
4. Read `docs/LOCAL_SETUP_GUIDE.md` for a fresh Python interpreter and exact commands to run Streamlit and FastAPI.
5. Study `docs/PROJECT_GUIDE.md`, `docs/EXPERIMENT_FINDINGS.md` and the corrected notebooks. The original notebooks and all original comments/notes are preserved, but the historical model is not deployed because it used unverified Churn Score and CLTV features.
6. Read `docs/GITHUB_GUIDE.md`, create an empty repo, review staged files and push. Private raw data, row-level artifacts, old notebook output and virtualenv are excluded by Git rules.
7. Read `docs/DEPLOYMENT_GUIDE.md`. GitHub Pages is the easiest no-server public demo; Streamlit gives you the fuller dashboard, and Render can host the optional API. Add your actual verified public links to README and CV.
8. Check `docs/VERIFICATION.md` for actual test results and what was not tested. Prepare interview questions using `docs/INTERVIEW_GUIDE.md`.

No retraining is required to run the delivered demo or API. Keep the backup until everything works in your environment. The final test AP is 0.6705, ROC-AUC 0.8586, F1 0.6327 and recall 66.19% at validation-selected threshold 0.37. These are measured corrected-model outcomes. Logistic regression has higher held-out AP (0.6874), and that is documented openly.
