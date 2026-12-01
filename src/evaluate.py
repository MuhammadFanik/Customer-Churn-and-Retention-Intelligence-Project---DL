# In the upcoming controlled deep learning experiments, we will train multiple neural networks with different configurations. Instead of writing the evaluation code repeatedly, we will define it once inside this file, and import it whenever required

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    precision_recall_curve,
    confusion_matrix,
    log_loss,
    auc)

# model -> Our trained Keras Neural Network
# X -> Preprocessed input features
# y -> Actual Churn Values
# threshold -> Classification threshold
def evaluate_model(model, X, y, threshold=0.5):
    y = np.asarray(y).ravel()

    # Generate probability predictions
    probabilities = model.predict(X, verbose=0).ravel()

    # Convert probabilities into Classes
    predictions = (probabilities >= threshold).astype(int)

    # Calculate confusion matrix
    tn, fp, fn, tp = confusion_matrix(y, predictions, labels=[0, 1]).ravel()

    # Calculate Precision-Recall curve
    precision_values, recall_values, _ = (precision_recall_curve(y, probabilities))

    # Store evaluation metrics
    results = {
        "Threshold": threshold,
        "Accuracy": accuracy_score(y, predictions),
        "Precision": precision_score(y, predictions, zero_division=0),
        "Recall": recall_score(y, predictions, zero_division=0),
        "F1": f1_score(y, predictions, zero_division=0),
        "ROC_AUC": roc_auc_score(y, probabilities),
        "PR_AUC": auc(recall_values, precision_values),
        "Average_Precision": average_precision_score(y, probabilities),
        "Loss": log_loss(y, probabilities, labels=[0, 1]),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn}

    return results
# Average Precision uses step-wise precision-recall integration; PR_AUC above
# uses trapezoids. Keras's PR AUC uses its own threshold-based approximation.
# Loss is unweighted log loss, excluding the regularization penalty; this makes
# it comparable across class-weighted and regularized neural networks.
