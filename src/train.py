# we will now train multiple neural networks with different configurations.
# Instead of defining each architecture separately, we will create a configurable function.

from src.backend import keras
from keras import layers

import numpy as np
import pandas as pd

from src.evaluate import evaluate_model


# Define the model building function
def build_model(
    input_dim,      # Number of input features
    hidden_units=(64, 32),  # Number and size of hidden layers
    activation="relu",  # Hidden layer activation function
    dropout_rate=0.0,   # Dropout regularization
    l1_strength=0.0,    # L1 regularization strength
    l2_strength=0.0,    # L2 regularization strength
    seed=42):           # Control random initialization

    keras.utils.set_random_seed(seed)
    model = keras.Sequential()
    model.add(keras.Input(shape=(input_dim,)))

    regularizer = None
    if l1_strength > 0 or l2_strength > 0:
        regularizer = keras.regularizers.L1L2(l1=l1_strength, l2=l2_strength)
    for units in hidden_units:
        model.add(layers.Dense(units,kernel_regularizer=regularizer))

        if activation == "leaky_relu":
            model.add(layers.LeakyReLU(negative_slope=0.01))
        else:
            model.add(layers.Activation(activation))
        if dropout_rate > 0:
            model.add(layers.Dropout(dropout_rate))

    model.add(layers.Dense(1, activation="sigmoid"))

    return model
# We will study the individual effects of these parameters in their respective experiments. For now, our objective is simply to make the architecture configurable.



# Creating a reusable compilation function
# Different experiments will require different optimizers, learning rates and gradient clipping configurations.
# Optimizer name --> Adam or SGD
# learning rate --> Control the magnitude of parameter updates
# momentum --> Enable momentum when using SGD
# clipnorm --> Limit individual gradient tensor norms
# model --> Neural network to compile
def compile_model(model, optimizer_name="adam", learning_rate=0.001, momentum=0.0, clipnorm=None):
    optimizer_name = optimizer_name.lower()

    if optimizer_name == "adam":
        optimizer = keras.optimizers.Adam(
            learning_rate=learning_rate,
            clipnorm=clipnorm)
    elif optimizer_name == "sgd":
        optimizer = keras.optimizers.SGD(
            learning_rate=learning_rate,
            momentum=momentum,
            clipnorm=clipnorm)
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")
    model.compile(
        optimizer=optimizer,
        loss=keras.losses.BinaryCrossentropy(),
        metrics=[keras.metrics.BinaryAccuracy(name="accuracy"),
            keras.metrics.Precision(name="precision"), keras.metrics.Recall(name="recall"),
            keras.metrics.AUC(name="roc_auc", curve="ROC"),
            keras.metrics.AUC(name="pr_auc", curve="PR")])

    return model



# Creating a reusable training function
#%%
def train_model(
    model,
    X_train,
    y_train,
    X_val,
    y_val,
    epochs=30,
    batch_size=32,
    class_weight=None,  # Adjust the importance of each class
    early_stopping=False,   # Stop training when validation performance stops improving
    patience=5, # Number of non-improving epochs tolerated
    verbose=1, extra_callbacks=None): # Display training process

    callbacks = list(extra_callbacks or [])

    if early_stopping:
        early_stop = keras.callbacks.EarlyStopping(
            monitor="val_pr_auc",
            mode="max",
            patience=patience,
            restore_best_weights=True)

        callbacks.append(early_stop)

    history = model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weight,
        callbacks=callbacks,
        shuffle=True,
        verbose=verbose)

    return history


def record_experiment(
    experiment_name,
    model,
    history,
    X_val,
    y_val,
    config):
    evaluation_results = evaluate_model(model, X_val, y_val, threshold=0.5)

    h = history.history

    results = {
        "Experiment": experiment_name,
        "Input_Features": X_val.shape[1],
        "Trainable_Parameters": int(
            sum(np.prod(w.shape) for w in model.trainable_weights)),
        "Epochs": len(h["loss"]),
        **config,

        "Best_Val_Loss": min(h["val_loss"]),
        "Best_Val_Loss_Epoch": int(np.argmin(h["val_loss"])) + 1,

        "Best_Val_PR_AUC": max(h["val_pr_auc"]),
        "Best_PR_AUC_Epoch": int(
            np.argmax(h["val_pr_auc"])
        ) + 1,

        "Final_Train_Loss": h["loss"][-1],
        "Final_Val_Loss": h["val_loss"][-1],
        "Final_Train_PR_AUC": h["pr_auc"][-1],
        "Final_Val_PR_AUC": h["val_pr_auc"][-1],
        "PR_AUC_Gap": (
            h["pr_auc"][-1] -
            h["val_pr_auc"][-1]),

        **evaluation_results
    }

    return results
# Previously, we manually recorded all these metrics. Now we can automate the process for every experiment.
#
# One important distinction: when early stopping restores the best weights, the final history metrics describe the last training epoch, whereas evaluation_results describes the restored model. We will account for this distinction when comparing models.



# Create a reusable visualization function
import matplotlib.pyplot as plt
def plot_training_comparison(
    reference_history,
    experiment_history,
    experiment_name):

    metrics = ["loss", "pr_auc"]

    for metric in metrics:
        plt.figure(figsize=(10, 6))
        plt.plot(
            range(1, len(reference_history[metric]) + 1),
            reference_history[metric],
            label="Reference Training",
            linestyle="--")

        plt.plot(
            range(1, len(reference_history[metric]) + 1),
            reference_history[f"val_{metric}"],
            label="Reference Validation")

        plt.plot(
            range(1, len(experiment_history[metric]) + 1),
            experiment_history[metric],
            label=f"{experiment_name} Training",
            linestyle="--")

        plt.plot(
            range(1, len(experiment_history[metric]) + 1),
            experiment_history[f"val_{metric}"],
            label=f"{experiment_name} Validation")

        plt.xlabel("Epoch")
        plt.ylabel(metric.upper())
        plt.title(f"{metric.upper()} Comparison")

        plt.legend()
        plt.grid(alpha=0.3)
        plt.show()


# This function will automatically generate two graphs for each experiment.

# Use a fresh optimizer for each trial; never carry momentum between trials.
