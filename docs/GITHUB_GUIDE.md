# Publish to GitHub — step by step

## 1. Prepare a public-safe repository
The ZIP contains your original private workbook, processed customer splits, original notebook outputs, historical models and complete corrected training artifacts. **Do not push all of those blindly.** The provided `.gitignore` excludes the raw workbook, processed arrays, private original notebooks (including customer rows), pickles, intermediate models, IDE state and secrets. Source-only public versions of your original notebooks are provided. The final public inference bundle is explicitly included. Verify any dataset redistribution terms before publishing raw data; the demo does not require it.

Create a free GitHub account at https://github.com and install Git for Windows from https://git-scm.com/download/win. In the PyCharm terminal at the project root, check `git --version`.

## 2. Create a new empty repository
Visit https://github.com/new. Name it `customer-churn-intelligence`. Start as Private if you want to review it first; a public portfolio repository is appropriate once reviewed. Do not initialize with README, license or .gitignore (local files already exist).

## 3. Initialize Git and review exactly what will be published
The delivered ZIP intentionally has no `.git` directory. Your old Git history remains in your original backup.
```powershell
git init -b main
git config user.name "YOUR NAME"
git config user.email "YOUR GITHUB NOREPLY EMAIL"
git add .
git status
git diff --cached --stat
git ls-files
```
Confirm `models/corrected/inference_schema.json`, `inference_weights.npz`, `final_metadata.json`, `streamlit_app.py`, `api/main.py`, `src/`, `reports/corrected/`, `README.md`, and `requirements.txt` are staged. Confirm `.venv`, `.env`, `.idea`, original data, processed data, and private notebooks are **not** staged. Check any other sensitive content manually. Do not force-add excluded files. For a mistakenly staged file, use `git rm --cached -- PATH` (only removes from Git index), then update `.gitignore`.

## 4. Commit and push
```powershell
git commit -m "Complete customer churn deep learning portfolio project"
git remote add origin https://github.com/YOUR-USERNAME/customer-churn-intelligence.git
git push -u origin main
```
Replace YOUR-USERNAME; authenticate using Git Credential Manager browser sign-in if prompted. Do not paste passwords or personal tokens into the project. If a remote already exists, inspect `git remote -v` and use `git remote set-url origin ...` if needed. If the remote is not empty, stop and review its history rather than force-pushing.

## 5. Review public view
Open your GitHub repository in a browser and verify README rendering, notebook sources and aggregate metrics. When ready, Settings → General → Danger Zone → Change repository visibility → Public (review GitHub warnings). Copy the repository URL. The GitHub page displays code; it does not run Streamlit or FastAPI. See `DEPLOYMENT_GUIDE.md` for a working URL.

## 6. Update later
```powershell
git status
git add README.md src/ reports/corrected/
git diff --cached --stat
git commit -m "Document model results and improvements"
git push
```
If deploying a new model, stage the updated three inference artifacts as well. Avoid publishing private customer data. Use `git log --oneline` to review history.

Official guide: https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github
