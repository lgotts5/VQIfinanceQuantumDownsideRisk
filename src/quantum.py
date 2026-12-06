"""
quantum.py
Quantum kernel SVM (QSVC) for predicting sharp drops in quantum computing stocks.

Same task and data as classical.py: predict whether a stock falls 10% or more
in the next 10 trading days, from 4 features per day.

How it works:
1. A quantum circuit (the ZZ feature map) encodes each day's 4 features
   on 4 qubits, one feature per qubit.
2. For every pair of days, the circuit measures how similar their quantum
   states are. That fills a table of similarities, the kernel matrix.
3. A regular classical SVM draws the boundary using that table.

Only step 2 is quantum. Everything else is ordinary Python, so the model is a
drop-in replacement for the RBF-kernel SVM in classical.py: same data, same
SVM, only the kernel changes.

What comes from other files in our project (not shown here): the feature
table, the drop labels and the train/test periods, as described in classical.py.

Tested with qiskit 2.x and qiskit-machine-learning 0.8 to 0.9.
Runs on a local simulator. Real hardware would swap in a hardware-backed kernel.

Next steps: replace demo_data() with the real feature table (vol_20d, vol_60d,
ret_60d, hyg_ret_20d), run it through the same walk-forward testing as the
classical models, and compare with the RBF-kernel SVM. A variational quantum
classifier (VQC) is a possible later extension.

Run:  python quantum.py   (uses made-up data, no downloads needed)
"""
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.svm import SVC
from qiskit_machine_learning.kernels import FidelityStatevectorKernel

try:  # newer Qiskit
    from qiskit.circuit.library import zz_feature_map, z_feature_map
except ImportError:  # older Qiskit
    from qiskit.circuit.library import ZZFeatureMap as zz_feature_map, ZFeatureMap as z_feature_map

from classical import demo_data


class QSVC:
    """Quantum kernel SVM with the same fit / decision_function interface as sklearn."""

    def __init__(self, n_qubits=4, reps=2, entangle=True):
        if entangle:  # ZZ feature map: links neighboring qubits (entanglement)
            fmap = zz_feature_map(n_qubits, reps=reps, entanglement="linear")
        else:         # Z feature map: no entanglement, used as a check
            fmap = z_feature_map(n_qubits, reps=reps)
        self.kernel = FidelityStatevectorKernel(feature_map=fmap)
        # Features become rotation angles, so scale them to [0, pi]
        self.scaler = make_pipeline(StandardScaler(), MinMaxScaler((0, np.pi)))
        self.svm = SVC(kernel="precomputed", class_weight="balanced")

    def fit(self, X, y):
        self.X_train = self.scaler.fit_transform(X)
        K_train = self.kernel.evaluate(self.X_train)           # quantum: train vs train
        self.svm.fit(K_train, y)
        return self

    def decision_function(self, X):
        X_q = np.clip(self.scaler.transform(X), 0, np.pi)
        K_test = self.kernel.evaluate(X_q, self.X_train)       # quantum: test vs train
        return self.svm.decision_function(K_test)


def get_quantum_models():
    return {
        "QSVC (ZZ feature map)": QSVC(entangle=True),
        "QSVC (Z feature map, no entanglement)": QSVC(entangle=False),
    }


if __name__ == "__main__":
    X, y = demo_data()
    split = int(len(y) * 0.75)  # train on earlier days, test on later days
    X_train, X_test, y_train, y_test = X[:split], X[split:], y[:split], y[split:]

    for name, model in get_quantum_models().items():
        model.fit(X_train, y_train)
        print(f"{name:38s} test ROC AUC = {roc_auc_score(y_test, model.decision_function(X_test)):.3f}")
