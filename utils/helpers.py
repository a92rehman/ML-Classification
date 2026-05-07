import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)
import json
import os
import time

FEATURE_COLS = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
TARGET_COL = 'target'
RANDOM_STATE = 42
TEST_SIZE = 0.2


def get_data_path():
    """Find heart.csv relative to caller location."""
    candidates = [
        os.path.join('..', 'data', 'heart.csv'),
        os.path.join('data', 'heart.csv'),
        'heart.csv'
    ]
    for path in candidates:
        if os.path.exists(path):
            return path
    raise FileNotFoundError("heart.csv not found. Run from notebooks/ or project root.")


def load_data():
    """Load heart disease dataset."""
    df = pd.read_csv(get_data_path())
    return df


def preprocess_data(df):
    """Remove outliers using IQR method."""
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1
    mask = ~((df < (Q1 - 1.5 * IQR)) | (df > (Q3 + 1.5 * IQR))).any(axis=1)
    return df[mask].reset_index(drop=True)


def split_data(df, scale=False):
    """Split into train/test. Optionally scale features."""
    X = df[FEATURE_COLS]
    y = df[TARGET_COL]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    if scale:
        scaler = StandardScaler()
        X_train = pd.DataFrame(scaler.fit_transform(X_train), columns=FEATURE_COLS, index=X_train.index)
        X_test = pd.DataFrame(scaler.transform(X_test), columns=FEATURE_COLS, index=X_test.index)
        return X_train, X_test, y_train, y_test, scaler
    return X_train, X_test, y_train, y_test


def evaluate_model(model, X_test, y_test, model_name, y_prob=None, cv_model=None, X_full=None, y_full=None):
    """Compute all classification metrics. Returns metrics dict."""
    y_pred = model.predict(X_test)

    if y_prob is None:
        if hasattr(model, 'predict_proba'):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, 'decision_function'):
            y_prob = model.decision_function(X_test)

    metrics = {
        'model': model_name,
        'accuracy': round(accuracy_score(y_test, y_pred), 4),
        'precision': round(precision_score(y_test, y_pred), 4),
        'recall': round(recall_score(y_test, y_pred), 4),
        'f1_score': round(f1_score(y_test, y_pred), 4),
        'roc_auc': round(roc_auc_score(y_test, y_prob), 4) if y_prob is not None else None,
    }

    # Cross-validation
    if cv_model is not None and X_full is not None and y_full is not None:
        cv_scores = cross_val_score(cv_model, X_full, y_full, cv=5, scoring='accuracy')
        metrics['cv_mean'] = round(cv_scores.mean(), 4)
        metrics['cv_std'] = round(cv_scores.std(), 4)

    return metrics, y_pred, y_prob


def plot_confusion_matrix(y_test, y_pred, model_name):
    """Plot confusion matrix as seaborn heatmap."""
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                xticklabels=['No Disease', 'Disease'],
                yticklabels=['No Disease', 'Disease'])
    ax.set_title(f'{model_name} - Confusion Matrix')
    ax.set_ylabel('Actual')
    ax.set_xlabel('Predicted')
    plt.tight_layout()
    plt.show()


def plot_roc_curve(y_test, y_prob, model_name):
    """Plot ROC curve with AUC."""
    if y_prob is None:
        print(f"No probability estimates for {model_name}, skipping ROC curve.")
        return
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    auc_val = roc_auc_score(y_test, y_prob)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color='#2563eb', lw=2, label=f'ROC (AUC = {auc_val:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', lw=1, alpha=0.5)
    ax.set_xlim([0, 1])
    ax.set_ylim([0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'{model_name} - ROC Curve')
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.show()


def plot_feature_importance(model, feature_names, model_name, top_n=13):
    """Plot feature importance as horizontal bar chart."""
    if hasattr(model, 'feature_importances_'):
        importances = model.feature_importances_
    elif hasattr(model, 'coef_'):
        importances = np.abs(model.coef_[0]) if model.coef_.ndim > 1 else np.abs(model.coef_)
    else:
        print(f"{model_name} doesn't support feature importance.")
        return

    indices = np.argsort(importances)[-top_n:]
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(range(len(indices)), importances[indices], color='#2563eb')
    ax.set_yticks(range(len(indices)))
    ax.set_yticklabels([feature_names[i] for i in indices])
    ax.set_xlabel('Importance')
    ax.set_title(f'{model_name} - Feature Importance')
    plt.tight_layout()
    plt.show()


def get_results_path():
    """Find results directory."""
    candidates = [
        os.path.join('..', 'results', 'model_results.json'),
        os.path.join('results', 'model_results.json'),
    ]
    for path in candidates:
        parent = os.path.dirname(path)
        if os.path.isdir(parent):
            return path
    return os.path.join('..', 'results', 'model_results.json')


def save_results(model_name, metrics_dict):
    """Save model results to shared JSON file."""
    path = get_results_path()
    results = {}
    if os.path.exists(path):
        with open(path, 'r') as f:
            results = json.load(f)
    results[model_name] = metrics_dict
    with open(path, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"Results saved for {model_name}")


def load_all_results():
    """Load all model results as DataFrame."""
    path = get_results_path()
    if not os.path.exists(path):
        raise FileNotFoundError(f"No results file at {path}. Run notebooks first.")
    with open(path, 'r') as f:
        results = json.load(f)
    return pd.DataFrame(results).T


def print_summary(metrics):
    """Print formatted metrics summary."""
    print("\n" + "=" * 50)
    print(f"  {metrics['model']} - Results Summary")
    print("=" * 50)
    for key, val in metrics.items():
        if key != 'model' and val is not None:
            print(f"  {key:>15}: {val:.4f}")
    print("=" * 50 + "\n")
