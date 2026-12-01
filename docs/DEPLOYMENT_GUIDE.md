# Public browser deployment

The project provides two independently deployable experiences. Recruiters can use the Streamlit dashboard without an account on your computer, and optionally test the FastAPI API. Both use the same frozen ANN weights, lightweight NumPy inference and schema. TensorFlow/Torch are not needed on the server; this reduces resource needs.

## A. Streamlit Community Cloud (recommended recruiter link)
1. Complete `GITHUB_GUIDE.md` and verify your GitHub repository contains the three inference artifacts, aggregate `reports/corrected` files, `requirements.txt`, and `streamlit_app.py`.
2. Sign in at https://share.streamlit.io using your GitHub account. Authorize access to your repository.
3. Choose Create app / Deploy an app from GitHub. Select repository `YOUR-USERNAME/customer-churn-intelligence`, branch `main`, main file `streamlit_app.py`.
4. In Advanced settings, choose Python 3.12; no secrets are needed. Choose an available custom subdomain, for example `yourname-churn-intelligence` (availability is not guaranteed).
5. Select Deploy. Check build logs if installation fails; use the deployment `requirements.txt` at the root, not the training requirements files.
6. Copy the actual `https://...streamlit.app` URL. Open a private browser window to verify public access. Check all five dashboard pages, submit the example profile, download the template and test a batch. Ensure your public app doesn't require your login.
7. Add the verified URL to the README and CV. Commit/push the README. Cloud rebuilds can take time, and free apps may sleep or have resource limits.

Official instructions: https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy

## B. Optional FastAPI web service on Render
1. Sign up at https://render.com and connect GitHub. Create a new Web Service for your repo (or use the included render.yaml Blueprint after reviewing settings).
2. Select Python runtime, branch `main`, repository root. Build command: `pip install -r requirements.txt`. Start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`. Set `PYTHON_VERSION=3.12.10` if the platform supports this version. Health check path: `/health`.
3. Review plan and pricing, choose free only if available/appropriate. Deploy. Render free instances may sleep and have memory limits; do not use the demo for production data.
4. Open the actual assigned `https://...onrender.com` URL: the root page has an interactive customer form. Add `/docs` for Swagger and `/health` to verify readiness. Test the synthetic example with POST `/predict`, `/predict/batch` and `/explain`.
5. Add verified links to your README. No domain or hosting has been created on your behalf.

Official instructions: https://render.com/docs/deploy-fastapi and https://render.com/docs/free

## Public checklist
- Open links from a private browser window.
- Ensure a synthetic profile predicts without accessing the training dataset.
- Confirm reports label validation vs test and historical vs corrected clearly.
- Do not upload real customer records, secrets, or private notebooks. The demo is not authenticated or rate-limited; do not expose it as a production customer-scoring service.
- If an app fails, inspect host logs, confirm paths, dependency Python version and committed artifact files. Do not report a working link until you verify it.

## C. Easiest working recruiter link — GitHub Pages (no Python server)
The delivered `docs/index.html` is a complete static application: it embeds the trained ANN weights and evaluates the same forward propagation in JavaScript. It supports individual predictions, local sensitivity, retention suggestions, and the experiment comparison. No customer data is transmitted. It does not provide the Streamlit batch interface or server API.

1. Upload the reviewed public repository as described in `GITHUB_GUIDE.md`.
2. In the repository, open **Settings → Pages**.
3. Under Build and deployment, choose **Deploy from a branch**, branch `main`, folder `/docs`. Click Save. The included `.nojekyll` file indicates a plain static site.
4. Once the Pages deployment completes, use the URL displayed in Settings → Pages (usually `https://YOUR-USERNAME.github.io/customer-churn-intelligence/`). This example is not a live URL yet.
5. Open it in an incognito window. Change the example's tenure or charges, click Predict churn, and verify the score updates. Use this public URL in your CV.

GitHub Pages supports this approach for public GitHub Free repositories. It does not run a Python backend, but the browser app really evaluates the frozen neural network. Official instructions: https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site

If you retrain the final model, run `python -m src.explainability` and `python -m src.build_static_demo` before committing the new inference artifacts and `docs/index.html`. Restart local apps to clear cached predictors.
