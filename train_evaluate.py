"""
Network Intrusion Detection — Model Training & Evaluation
=============================================================
Trains and compares several classifiers on the (synthetic) network traffic
dataset for binary intrusion detection (normal vs. attack), then does a
deeper multi-class evaluation (normal / dos / probe / r2l / u2r) with the
best-performing model.

Models compared: Logistic Regression, Random Forest, Gradient Boosting.
Outputs: metrics table, confusion matrices, ROC curve, feature importances.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc, ConfusionMatrixDisplay
)

from data_generator import generate_dataset
from preprocessing import load_and_prepare

DATA_PATH = "network_traffic.csv"


def ensure_data():
    import os
    if not os.path.exists(DATA_PATH):
        df = generate_dataset(20000)
        df.to_csv(DATA_PATH, index=False)
    return DATA_PATH


def train_and_compare_binary(X_train, X_test, y_train, y_test, label_enc):
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, class_weight="balanced"),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=42),
    }

    results = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        proba = model.predict_proba(X_test)[:, 1]

        results.append({
            "Model": name,
            "Accuracy": accuracy_score(y_test, preds),
            "Precision": precision_score(y_test, preds),
            "Recall": recall_score(y_test, preds),
            "F1-score": f1_score(y_test, preds),
        })
        fitted[name] = (model, preds, proba)

    results_df = pd.DataFrame(results).sort_values("F1-score", ascending=False)
    return results_df, fitted


def plot_confusion_matrices(fitted, y_test, label_enc, out_path):
    fig, axes = plt.subplots(1, len(fitted), figsize=(5 * len(fitted), 4.5))
    if len(fitted) == 1:
        axes = [axes]
    for ax, (name, (model, preds, _)) in zip(axes, fitted.items()):
        cm = confusion_matrix(y_test, preds)
        disp = ConfusionMatrixDisplay(cm, display_labels=label_enc.classes_)
        disp.plot(ax=ax, colorbar=False, cmap="Blues")
        ax.set_title(name)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved -> {out_path}")


def plot_roc_curves(fitted, y_test, out_path):
    fig, ax = plt.subplots(figsize=(6.5, 6))
    for name, (model, preds, proba) in fitted.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, label=f"{name} (AUC = {roc_auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random guess")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves — Binary Intrusion Detection")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved -> {out_path}")


def plot_feature_importance(model, feature_names, out_path, top_n=15):
    importances = model.feature_importances_
    idx = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(8, 6))
    sns.barplot(x=importances[idx], y=[feature_names[i] for i in idx], ax=ax, color="steelblue")
    ax.set_title("Top Feature Importances (Random Forest)")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    print(f"Saved -> {out_path}")


def multiclass_evaluation(out_path_cm):
    """Deeper look: can the model distinguish attack *types*, not just normal/attack?"""
    X_train, X_test, y_train, y_test, label_enc, feature_names = load_and_prepare(
        DATA_PATH, target="class"
    )
    model = RandomForestClassifier(n_estimators=250, max_depth=14, random_state=42, class_weight="balanced")
    model.fit(X_train, y_train)
    preds = model.predict(X_test)

    print("\n" + "=" * 60)
    print("MULTI-CLASS EVALUATION (attack type classification)")
    print("=" * 60)
    print(classification_report(y_test, preds, target_names=label_enc.classes_))

    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(7, 6))
    disp = ConfusionMatrixDisplay(cm, display_labels=label_enc.classes_)
    disp.plot(ax=ax, cmap="Purples", colorbar=True, xticks_rotation=45)
    ax.set_title("Multi-class Confusion Matrix (Attack Type)")
    fig.tight_layout()
    fig.savefig(out_path_cm, dpi=150)
    print(f"Saved -> {out_path_cm}")

    return model, feature_names


if __name__ == "__main__":
    ensure_data()

    print("Loading and preprocessing data (binary: normal vs. attack)...")
    X_train, X_test, y_train, y_test, label_enc, feature_names = load_and_prepare(
        DATA_PATH, target="label"
    )
    print(f"Train size: {X_train.shape}, Test size: {X_test.shape}")
    print(f"Classes: {list(label_enc.classes_)}\n")

    print("Training models: Logistic Regression, Random Forest, Gradient Boosting...\n")
    results_df, fitted = train_and_compare_binary(X_train, X_test, y_train, y_test, label_enc)

    print("=" * 60)
    print("BINARY CLASSIFICATION RESULTS (normal vs. attack)")
    print("=" * 60)
    print(results_df.to_string(index=False))

    plot_confusion_matrices(fitted, y_test, label_enc, "confusion_matrices_binary.png")
    plot_roc_curves(fitted, y_test, "roc_curves.png")

    rf_model = fitted["Random Forest"][0]
    plot_feature_importance(rf_model, feature_names, "feature_importance.png")

    multiclass_model, mc_feature_names = multiclass_evaluation("confusion_matrix_multiclass.png")

    results_df.to_csv("model_comparison_results.csv", index=False)
    print("\nSaved model_comparison_results.csv")
    print("\nDone.")
