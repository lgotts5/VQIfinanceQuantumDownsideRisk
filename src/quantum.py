# quantum.py
# Quantum machine learning models built with Qiskit.
#
# See src/README.md for what to copy from experiments/ and which
# config.yaml settings to read.
#
# What this file needs to do:
# 1. Use 4 features, one per qubit: vol_20d, vol_60d, ret_60d and
#    hyg_ret_20d (config.yaml: quantum_features). These were the strongest
#    features in experiments/.
# 2. Standardize the features, then scale them to rotation angles (0 to pi).
#    Fit the scaling on training rows only.
# 3. Build a quantum support vector classifier (QSVC): encode each day with
#    zz_feature_map (linear entanglement, 1 to 2 repeats), compute the kernel
#    matrix with FidelityStatevectorKernel, and train
#    sklearn's SVC(kernel="precomputed") on it. Build this one first.
# 4. Run the same model with z_feature_map (no entanglement) as a check on
#    whether the entanglement helps.
# 5. Later, maybe build a variational quantum classifier (VQC): a feature map
#    plus a trainable circuit like real_amplitudes, trained with an optimizer.
# 6. Run on a local simulator first. Real hardware comes later, if at all,
#    on a small sample of days, since each kernel entry is its own circuit.
#
# Models need the same interface as classical.py so evaluate.py can run them.
#
# Suggested function: get_quantum_models, returning a dict of name to model
