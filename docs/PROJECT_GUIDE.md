# Project guide — Customer Churn Prediction and Retention Intelligence

## Business problem
Rank customers by likelihood of leaving, prioritize human retention review and expose an accessible demonstration. Classification is binary: Churn Value=1 is churn. Model scores are not treatment effects or calibrated guarantees.

## Audit of the original work
The uploaded Excel workbook has 7,043 unique customers (1,869 churners). Original notebooks, their comments and outputs are preserved. Historical feature selection retained Churn Score and CLTV, which have no verified point-in-time provenance; Churn Score is especially target-associated. The historical scaled and unscaled APs (0.903072 and 0.867789) are therefore not valid deployment claims. The corrected allowlist excludes these fields, outcome variables, identifiers and geography/constants. Total Charges actually has 11 blanks after numeric coercion, all zero tenure; these are set to zero. One-hot encoding retains all categories, so corrected input dimension is 46, not 32. This is a deliberate methodological change. Original artifacts remain in their original paths; corrected artifacts live in `models/corrected` and `reports/corrected`.

## Data flow
Workbook → clean explicit feature allowlist → stratified 70/15/15 split (4,930/1,056/1,057) → fit encoder/scaler on train only → ANN experiments → validation AP selection → validation F1 threshold → held-out test → export frozen weights and schema → FastAPI / Streamlit. Logistic regression is a supporting benchmark, not the deployed model.

## Neural network mechanics
Input dimension 46; dense 64 ReLU → dense 32 ReLU → sigmoid scalar. Parameters (46+1)×64 + (64+1)×32 + (32+1)×1 = 5,121. Binary cross-entropy penalizes confidently incorrect predictions. Backpropagation uses chain rule to differentiate loss; optimizer steps change weights. Standardization uses train means/standard deviations. Training fixes seed 42, batch 32, 30 epochs maximum, architecture fixed. The corrected runs use Keras on Torch with an explicit CPU training loop and a TensorFlow/Keras-fit alternative. Different optimization implementations can vary; comparisons use the same loop within this run.

## Controlled experiments
See `notebooks/2-experiments.ipynb` for each topic and figures. Each single-factor trial changes one baseline configuration; the combined trial is a predeclared candidate. SGD uses LR=.001, momentum=.9 when enabled, Adam uses LR=.001. Class weights use training prevalence. Early stopping monitors validation PR-AUC with patience 5 and restores best weights. Clipping is per tensor norm 1, not global. Dropout=.2, L1=.0001, L2=.001. Gradient probe uses a fixed train-only batch after each epoch. Record both best and final history metrics and returned-model validation metrics separately. These are exploratory single-seed comparisons, not a comprehensive hyperparameter search.

## Metrics and threshold
AP is the primary model ranking metric; ROC-AUC and PR-AUC are supplementary. AP is step-wise; trapezoidal PR-AUC and Keras threshold-interpolated AUC differ. Unweighted validation BCE/log loss is comparable across training objectives. Threshold 0.5 is used for the experiment table; final threshold maximizes validation F1 (grid 0.00–1.00, step .01), with lower threshold tie-breaker. Alternate hypothetical cost and recall policies are recorded but not deployed. The held-out test results are not used to tune anything.

## Explainability
Global importance is grouped raw-feature permutation importance (5 repetitions on validation, AP drop). Local sensitivity replaces one feature with train median/mode, then measures the change in score. Values are signed differences, not additive attributions, and can involve implausible combinations. Correlated features can mask importance. Exploratory subgroup metrics are provided, not fairness certification. Rule-based recommendations are human-review prompts. To estimate treatment benefit, run a randomized retention intervention experiment.

## File map
- `notebooks/1-eda.ipynb`, `4-dl_experiments.ipynb`: historical learning material (private).
- `notebooks/3-reference_model.ipynb`, `2-experiments.ipynb`, `5-final_evaluation.ipynb`, `6-explainability.ipynb`: corrected educational walkthroughs.
- `src/preprocessing.py`: schema, split, train-only transforms.
- `src/train.py`: reusable Keras model functions, with original comments retained.
- `src/fast_training.py`: explicit Torch-backed Keras training loop.
- `src/experiments.py`: actual trial runner, threshold selection, held-out test.
- `src/explainability.py`: export/parity, importance, subgroup analysis.
- `src/predict.py`: portable inference, explanations and retention rules.
- `api/main.py`, `streamlit_app.py`: API and browser UI.
- `tests/`: automated validation and API tests.
- `reports/corrected/`: measured outcomes; historical reports outside that subdirectory.

## Limitations
Synthetic/educational sample data; no proof of a temporal prediction horizon, no prospective validation, no calibration or drift checks, one seed, no causal retention evidence. Gender and senior status require governance and fairness assessment before production use. The public demo accepts synthetic records and is not designed as an authenticated production service. Training code and results are provided; Windows and hosted deployment must be verified by the user.
