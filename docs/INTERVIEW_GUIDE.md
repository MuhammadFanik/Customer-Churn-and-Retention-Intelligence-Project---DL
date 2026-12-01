# Interview preparation

## 60-second project pitch
“I built an end-to-end customer churn intelligence project on the IBM Telco sample. I established a neural-network reference, audited feature leakage, rebuilt the inputs using only plausible pre-decision data, and compared optimization, activation, class weighting, early stopping, clipping and regularization. I ranked candidates by validation average precision, selected a threshold on validation and then evaluated on a held-out test set. Logistic regression is a transparent benchmark. I exposed the frozen Keras ANN through an API and a browser dashboard with explanations and retention suggestions.” Use the actual final metrics in `EXPERIMENT_FINDINGS.md`, not historical inflated values.

## Questions to prepare
| Question | Defensible answer |
|---|---|
| Why use DL for tabular data? | This is a learning project to study neural networks. Logistic regression is a sanity benchmark; DL is not necessarily superior. A production decision would compare tree-based methods as well. |
| Why remove Churn Score? | Its derivation and prediction-time availability were not verified; it is closely tied to target. Including it risks circular predictions. CLTV is also conservatively excluded. |
| Why restore Total Charges? | Actual numeric coercion revealed 11 blanks at zero tenure, not a completely empty column. Zero is reasonable for those newly subscribed rows. |
| Why stratify? | Preserve prevalence across disjoint splits. Split before fitting any transforms. Temporal split would be preferable with dated records. |
| Why AP? | It focuses on positive-class ranking and precision/recall under imbalance; the no-skill reference is prevalence. It is different from accuracy and ROC-AUC. |
| Why not maximize recall only? | Predicting everyone churn yields recall 1 but low precision and many unnecessary interventions. Select a threshold with the business tradeoff in mind. |
| Adam vs SGD? | Adam adapts step size from gradient moments; SGD uses direct gradient steps and momentum accumulates direction. Same LR is controlled but not optimal for each optimizer. |
| How does scaling help? | Input magnitude influences gradient magnitudes; standardization can improve conditioning. Adam does not remove every scaling issue. |
| ReLU vs Leaky ReLU? | Negative ReLU inputs have zero slope; Leaky ReLU retains a small slope. The difference may or may not improve this dataset. |
| Why class weighting? | Increase minority-class contribution to BCE; can shift score calibration and precision/recall. We compare unweighted evaluation log loss. |
| Early stopping? | Stop after 5 nonimproving validation PR-AUC epochs and restore best weights; last history epoch may differ from restored model. |
| Gradient clipping? | Bound per-tensor gradient norm, before optimizer step. Fixed-batch probe is diagnostic, not full gradient history. |
| L1 vs L2 vs dropout? | L1 penalizes absolute weights; L2 squared weights; dropout randomly masks hidden activations in training only. |
| What does local importance mean? | Score difference after replacing one feature with a training reference. Not SHAP, not causal, not additive. |
| How deploy without TensorFlow? | Export identical dense kernels, biases, scaler statistics and one-hot ordering. NumPy forward propagation uses the same activations; parity is measured on validation. |
| Why preserve test set? | Selection based only on validation. Test estimates generalization of the frozen model; repeated tuning on test invalidates it. |
| How would you improve? | Repeated seeds, cross-validation or temporal split, calibration, subgroup auditing, drift monitoring, causal retention experiments, comparison with stronger tabular baselines. |

## Live demonstration
Open the Streamlit app, describe audit and validation chart, score the synthetic profile, explain local sensitivity, batch-score a template, then show API documentation and GitHub README. Be ready to walk through `src/preprocessing.py`, `src/train.py`, `src/experiments.py`, and `src/predict.py`. Acknowledge that some project implementation was AI-assisted and demonstrate that you understand it. Do not claim unverified host deployment or fabricated numbers.
