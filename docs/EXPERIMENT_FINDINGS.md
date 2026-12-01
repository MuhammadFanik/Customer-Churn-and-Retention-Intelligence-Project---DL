# Corrected experiment findings — measured results

All 12 ANN experiments completed (30 epochs maximum, seed 42); early stopping ended its individual run at epoch 17 and the combined model at epoch 26. The run used Keras 3.13.2 with the Torch backend and an explicit mini-batch training loop. The original historical metrics are not used to select the final model. All values below are from saved reports, not illustrative estimates.

## Validation comparisons

| Candidate | Epochs | Average Precision | ROC-AUC | F1 at 0.50 | Unweighted log loss |
|---|---:|---:|---:|---:|---:|
| Scaled reference | 30 | 0.6134 | 0.8366 | 0.6003 | 0.4511 |
| Unscaled | 30 | 0.5288 | 0.7320 | 0.5321 | 2.1230 |
| SGD | 30 | 0.6011 | 0.8262 | 0.4835 | 0.4449 |
| SGD + momentum | 30 | 0.6347 | 0.8492 | 0.6012 | 0.4129 |
| Leaky ReLU | 30 | 0.6240 | 0.8404 | 0.6027 | 0.4441 |
| Class weighting | 30 | 0.6132 | 0.8348 | 0.6142 | 0.5474 |
| Early stopping | 17 | 0.6387 | 0.8446 | 0.5755 | 0.4215 |
| Gradient clipping | 30 | 0.6117 | 0.8343 | 0.6014 | 0.4532 |
| Dropout | 30 | 0.6235 | 0.8395 | 0.5789 | 0.4280 |
| L1 | 30 | 0.6290 | 0.8454 | 0.6113 | 0.4229 |
| L2 | 30 | 0.6290 | 0.8465 | 0.6043 | 0.4176 |
| Combined | 26 | 0.6398 | 0.8501 | 0.6072 | 0.4120 |
| Logistic regression | — | 0.6337 | 0.8491 | 0.6318 | 0.4147 |

AP reference prevalence is 0.2652 on validation. Scaled reference beats unscaled by 0.0846 AP under these fixed settings. Momentum improves on vanilla SGD by 0.0336 AP; same LR comparison does not establish optimal optimizer. Leaky ReLU modestly improves AP. Class weighting increases recall from 0.6143 to 0.8214 at 0.50, while precision decreases from 0.5870 to 0.4904 and log loss worsens. Early stopping restores epoch 12 and improves AP by 0.0253. Gradient clipping yields no material improvement in this single run; fixed-batch norms are diagnostics, not proof of exploding gradients. Dropout, L1 and L2 each improve AP slightly. Combined early stopping/dropout/L2 yields best ANN validation AP and a lower final-history PR-AUC gap (0.0606 versus 0.1656 for scaled reference). The improvement over early stopping alone is only 0.0010 AP; repeated seeds are needed before claiming superiority.

## Selected model
`ANN_12_Combined`: 46 encoded inputs, hidden layers 64 and 32, ReLU, sigmoid output, 5,121 trainable parameters. Adam 0.001, dropout 0.2, L2 0.001, batch size 32, patience 5. Restored best validation PR-AUC weights from epoch 21; stopped at 26. Validation AP 0.639753. Threshold 0.37 chosen by maximum validation F1 (0.633914). Alternate validation thresholds: 0.08 for illustrative FP=20/FN=200 cost and 0.25 for minimum recall 0.80 with maximum precision. Neither alternate is deployed.

## Held-out test (1,057 customers, 281 positives)

| Metric | Final ANN, threshold 0.37 | Same ANN, threshold 0.50 | Logistic regression, threshold 0.50 |
|---|---:|---:|---:|
| Average Precision | 0.6705 | 0.6705 | 0.6874 |
| ROC-AUC | 0.8586 | 0.8586 | 0.8588 |
| Accuracy | 79.56% | 80.79% | 81.36% |
| Precision | 60.59% | 68.57% | 67.95% |
| Recall | 66.19% | 51.25% | 56.58% |
| F1 | 0.6327 | 0.5866 | 0.6175 |
| Log loss | 0.4008 | 0.4008 | 0.4004 |
| TN / FP / FN / TP | 655 / 121 / 95 / 186 | 710 / 66 / 137 / 144 | 701 / 75 / 122 / 159 |

Lowering the ANN threshold identifies 42 additional churners while increasing false positives by 55. The deployed ANN remains the chosen model because this is a neural-network study and it won the validation ANN selection, not because it dominates every held-out metric. Logistic regression has higher test AP and similar ROC-AUC/log loss. A production selection would consider a separately validated operational threshold, calibration, stability, and costs for both models. Comparing F1 across different thresholds is not a pure architecture comparison.

## Explainability and verification
Top validation permutation importance: tenure months (AP drop 0.0912), contract (0.0365), internet service (0.0245), dependents (0.0219), total charges (0.0161). These are predictive associations, not causal churn drivers. The portable NumPy model matched Keras on all 1,056 validation rows: max absolute probability error 1.1921e-7; 100% decision agreement. See `reports/corrected/inference_parity.json`, `permutation_importance.csv` and `validation_subgroups.csv`.

## Key limitations
Single fixed split and seed; hyperparameters not exhaustively tuned; no timestamp-based prospective validation or calibration. Dataset provenance must be reviewed before any operational use. Class weighting affects calibration. No intervention-effect estimates. Do not claim causality or guaranteed savings. The original uploaded scores are historical because questionable features were present.
