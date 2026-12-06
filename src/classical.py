# classical.py
# Classical machine learning models.
#
# See src/README.md for what to copy from experiments/ and which
# config.yaml settings to read.
#
# The models tested so far are in experiments/common.py (all_models).
#
# What this file needs to do:
# 1. Logistic regression as the simple, interpretable baseline.
# 2. Tree models: random forest and gradient boosting. With market/macro
#    features these were the best so far.
# 3. Support vector machine with an RBF kernel. This is the direct
#    comparison to the quantum kernel model (QSVC).
# 4. A second RBF SVM trained on the same 4 features the QSVC uses
#    (vol_20d, vol_60d, ret_60d, hyg_ret_20d), so the head-to-head is fair.
#
# Every model needs fit() and a way to score days (predict_proba or
# decision_function) so evaluate.py can treat them identically.
# Scikit-learn models already work this way.
# Use class_weight="balanced" so both classes count equally.
#
# Suggested function: get_classical_models, returning a dict of name to model
