"""
classical.py
Classical models for predicting sharp drops in quantum computing stocks.

The task: for each stock and trading day, predict whether the stock falls 10% or
more at any point in the next 10 trading days (1 = drop, 0 = no drop).

What comes from other files in our project (not shown here):
- Data and features: daily prices for IONQ, RGTI, QBTS and QUBT, turned into
  features like recent returns and volatility. Each row is one stock on one day.
- Testing: every model is trained on earlier dates and tested on later ones,
  across 5 time periods, and scored with ROC AUC.

The RBF-kernel SVM is the key model here. It is the classical twin of the
quantum kernel model in quantum.py, so comparing the two isolates the kernel.

Next steps: replace demo_data() with the real feature table, and run every
model through the shared walk-forward testing code (see src/README.md).

Run:  python classical.py   (uses made-up data, no downloads needed)
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def get_classical_models(seed=42):
    """Classical models, all with the same fit / score interface."""
    return {
        # Simple, interpretable baseline: a straight-line boundary
        "Logistic regression": make_pipeline(
            StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)),
        # Tree ensemble: catches interactions between features
        "Random forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=20, class_weight="balanced", random_state=seed),
        "Gradient boosting": HistGradientBoostingClassifier(
            max_depth=3, learning_rate=0.05, max_iter=200, min_samples_leaf=20,
            class_weight="balanced", random_state=seed),
        # Classical twin of the quantum model: an SVM with a classical (RBF) kernel
        "SVM (RBF kernel)": make_pipeline(
            StandardScaler(), SVC(kernel="rbf", class_weight="balanced")),
    }


def score(model, X_test):
    """A risk score per day. Higher means more likely to drop."""
    if hasattr(model, "decision_function"):
        return model.decision_function(X_test)
    return model.predict_proba(X_test)[:, 1]


def demo_data(n_days=600, seed=0):
    """Made-up data shaped like ours: 4 features per day and a 0/1 drop label.
    Replace with the real feature table and labels."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n_days, 4))  # vol_20d, vol_60d, ret_60d, hyg_ret_20d
    signal = 0.8 * X[:, 0] + 0.5 * X[:, 2] * X[:, 3]
    y = (signal + rng.normal(size=n_days) > 0).astype(int)
    return X, y


if __name__ == "__main__":
    X, y = demo_data()
    split = int(len(y) * 0.75)  # train on earlier days, test on later days
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]

    for name, model in get_classical_models().items():
        model.fit(X_train, y_train)
        print(f"{name:22s} test ROC AUC = {roc_auc_score(y_test, score(model, X_test)):.3f}")
