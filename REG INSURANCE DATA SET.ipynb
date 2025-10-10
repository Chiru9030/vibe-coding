# Kaggle Playground Series S4E12 - Strong Baseline
# Requirements: pandas, numpy, scikit-learn, lightgbm

import pandas as pd
import numpy as np
from sklearn.model_selection import KFold
from sklearn.preprocessing import LabelEncoder
import lightgbm as lgb

# RMSLE metric
def rmsle(y_true, y_pred):
    y_true = np.maximum(y_true, 0)
    y_pred = np.maximum(y_pred, 0)
    return np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true))**2))

# Load data
train = pd.read_csv("train.csv")
test = pd.read_csv("test.csv")

TARGET = "Premium Amount"
IDCOL = "id"

y = train[TARGET].values
y_log = np.log1p(y)  # log-transform target

# Drop id & target from features
drop_cols = [c for c in [TARGET, IDCOL] if c in train.columns]
X = train.drop(columns=drop_cols)
X_test = test.drop(columns=[c for c in [IDCOL] if c in test.columns])

# -----------------------------
# Feature Engineering
# -----------------------------
num_cols = X.select_dtypes(include=[np.number]).columns.tolist()
cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

# Fill missing values
for c in num_cols:
    X[c] = X[c].fillna(X[c].median())
    X_test[c] = X_test[c].fillna(X_test[c].median())

# Target Encoding for categoricals
for c in cat_cols:
    # Compute mean target per category
    mapping = train.groupby(c)[TARGET].mean()
    X[c] = X[c].map(mapping)
    X_test[c] = X_test[c].map(mapping)

    # Fill new categories in test with global mean
    X_test[c] = X_test[c].fillna(y.mean())

X_values = X.values
X_test_values = X_test.values
feature_names = X.columns.tolist()

# -----------------------------
# LightGBM Cross-validation
# -----------------------------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
oof_preds_log = np.zeros(X_values.shape[0])
test_preds_log = np.zeros(X_test_values.shape[0])

lgb_params = {
    "objective": "regression",
    "metric": "mse",
    "learning_rate": 0.05,
    "num_leaves": 128,
    "min_data_in_leaf": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbosity": -1,
    "seed": 42,
    "n_jobs": -1,
}

from lightgbm import early_stopping, log_evaluation

for fold, (tr_idx, val_idx) in enumerate(kf.split(X_values)):
    print(f"\n===== Fold {fold+1} =====")
    X_tr, X_val = X_values[tr_idx], X_values[val_idx]
    y_tr, y_val = y_log[tr_idx], y_log[val_idx]

    dtrain = lgb.Dataset(X_tr, label=y_tr)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)

    model = lgb.train(
        lgb_params,
        dtrain,
        num_boost_round=5000,
        valid_sets=[dtrain, dval],
        valid_names=["train","valid"],
        callbacks=[
            early_stopping(stopping_rounds=100),
            log_evaluation(100)
        ]
    )

    oof_preds_log[val_idx] = model.predict(X_val, num_iteration=model.best_iteration)
    test_preds_log += model.predict(X_test_values, num_iteration=model.best_iteration) / kf.n_splits

# -----------------------------
# Post-processing
# -----------------------------
oof_preds = np.expm1(oof_preds_log)
test_preds = np.expm1(test_preds_log)
oof_preds = np.clip(oof_preds, 0, None)
test_preds = np.clip(test_preds, 0, None)

cv_score = rmsle(y, oof_preds)
print(f"\nCV RMSLE = {cv_score:.6f}")

# -----------------------------
# Feature Importance
# -----------------------------
import matplotlib.pyplot as plt

importance = model.feature_importance(importance_type="gain")
feat_imp = pd.DataFrame({
    "Feature": feature_names,
    "Importance": importance
}).sort_values(by="Importance", ascending=False)

print("\nTop 10 Features:")
print(feat_imp.head(10))

# Optional: plot top 10
plt.figure(figsize=(8,6))
plt.barh(feat_imp['Feature'].head(10)[::-1], feat_imp['Importance'].head(10)[::-1])
plt.xlabel("Gain Importance")
plt.title("Top 10 Feature Importances")
plt.show()

# -----------------------------
# Submission
# -----------------------------
submission = pd.DataFrame({
    IDCOL: test[IDCOL],
    TARGET: test_preds
})
submission.to_csv("submission.csv", index=False, float_format="%.6f")
print("\n✅ submission.csv saved successfully!")
