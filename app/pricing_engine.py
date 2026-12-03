from __future__ import annotations

import csv
import math
from collections import defaultdict
from pathlib import Path
from typing import Any

FEATURE_NAMES = [
    "age",
    "annual_income_log",
    "dependents",
    "health_score",
    "previous_claims",
    "vehicle_age",
    "credit_score",
    "duration_years",
    "is_smoker",
    "policy_premium",
    "policy_comprehensive",
    "urban_property",
    "is_married",
]


def _featurize(row: dict[str, Any]) -> list[float]:
    def num(key: str, alt: str, default: float) -> float:
        raw = row.get(key, row.get(alt, default))
        try:
            return float(raw) if raw not in (None, "") else default
        except (TypeError, ValueError):
            return default

    def text(key: str, alt: str, default: str) -> str:
        return str(row.get(key, row.get(alt, default)) or default).strip().lower()

    age = num("age", "Age", 38.0)
    income = max(0.0, num("annual_income", "Annual Income", 55000.0))
    deps = num("dependents", "Number of Dependents", 1.0)
    health = num("health_score", "Health Score", 55.0)
    claims = num("previous_claims", "Previous Claims", 1.0)
    v_age = num("vehicle_age", "Vehicle Age", 5.0)
    credit = num("credit_score", "Credit Score", 680.0)
    dur = num("insurance_duration", "Insurance Duration", 4.0)
    smoker = text("smoking_status", "Smoking Status", "no")
    ptype = text("policy_type", "Policy Type", "comprehensive")
    prop = text("property_type", "Property Type", "urban")
    marital = text("marital_status", "Marital Status", "married")

    return [
        age,
        math.log1p(income),
        deps,
        health,
        claims,
        v_age,
        credit,
        dur,
        1.0 if smoker == "yes" else 0.0,
        1.0 if ptype == "premium" else 0.0,
        1.0 if ptype == "comprehensive" else 0.0,
        1.0 if prop == "urban" else 0.0,
        1.0 if marital == "married" else 0.0,
    ]


class ActuarialPricingModel:
    """5-Fold CV Log-Ridge Regression optimizing RMSLE on real insurance policy CSV cohorts."""

    def __init__(self, csv_path: str) -> None:
        self.csv_path = csv_path
        self.means: list[float] = [0.0] * len(FEATURE_NAMES)
        self.stds: list[float] = [1.0] * len(FEATURE_NAMES)
        self.weights: list[float] = [0.0] * len(FEATURE_NAMES)
        self.bias: float = 0.0
        self.metrics: dict[str, Any] = {}
        self.tier_benchmarks: list[dict[str, Any]] = []
        self.trained: bool = False

    def _fit_ridge(self, X_raw: list[list[float]], y_log: list[float]) -> tuple[list[float], list[float], list[float], float]:
        d = len(FEATURE_NAMES)
        n = float(len(X_raw))
        means = [sum(r[j] for r in X_raw) / n for j in range(d)]
        stds = [max(1e-6, math.sqrt(sum((r[j] - means[j]) ** 2 for r in X_raw) / n)) for j in range(d)]
        X_std = [[(r[j] - means[j]) / stds[j] for j in range(d)] for r in X_raw]

        weights = [0.0] * d
        bias = sum(y_log) / n
        lr = 0.16
        l2 = 1e-3
        for epoch in range(90):
            gw = [0.0] * d
            gb = 0.0
            for xi, yi in zip(X_std, y_log):
                pred = bias + sum(w * x for w, x in zip(weights, xi))
                err = pred - yi
                gb += err
                for j in range(d):
                    gw[j] += err * xi[j]
            step = lr / (1.0 + 0.02 * epoch)
            bias -= step * (gb / n)
            for j in range(d):
                weights[j] -= step * ((gw[j] / n) + l2 * weights[j])
        return means, stds, weights, bias

    @staticmethod
    def _predict_log(x_raw: list[float], means: list[float], stds: list[float], weights: list[float], bias: float) -> float:
        return bias + sum(w * ((x - m) / s) for x, m, s, w in zip(x_raw, means, stds, weights))

    def load_and_train(self) -> None:
        path = Path(self.csv_path)
        if not path.exists():
            raise FileNotFoundError(f"Insurance dataset '{self.csv_path}' not found.")

        rows_X: list[list[float]] = []
        rows_y: list[float] = []
        rows_y_log: list[float] = []
        tier_sums: dict[str, list[float]] = defaultdict(list)

        with path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            for r in reader:
                prem = max(1.0, float(r.get("Premium Amount", 500.0)))
                ptype = str(r.get("Policy Type", "Basic")).strip()
                rows_X.append(_featurize(r))
                rows_y.append(prem)
                rows_y_log.append(math.log1p(prem))
                tier_sums[ptype].append(prem)

        if len(rows_X) < 25:
            raise ValueError("Insufficient policy rows for 5-fold actuarial cross-validation.")

        # 5-fold cross-validation RMSLE & scatter points
        fold_rmsles: list[float] = []
        oof_pairs: list[dict[str, float]] = []
        abs_errors: list[float] = []
        residual_logs: list[float] = []

        for fold in range(5):
            X_tr = [x for idx, x in enumerate(rows_X) if idx % 5 != fold]
            y_tr_log = [y for idx, y in enumerate(rows_y_log) if idx % 5 != fold]
            X_va = [x for idx, x in enumerate(rows_X) if idx % 5 == fold]
            y_va = [y for idx, y in enumerate(rows_y) if idx % 5 == fold]

            m, s, w, b = self._fit_ridge(X_tr, y_tr_log)
            sq_log = 0.0
            for xi, actual in zip(X_va, y_va):
                p_log = self._predict_log(xi, m, s, w, b)
                pred = max(0.0, math.expm1(p_log))
                sq_log += (math.log1p(pred) - math.log1p(actual)) ** 2
                abs_errors.append(abs(pred - actual))
                residual_logs.append(abs(p_log - math.log1p(actual)))
                if len(oof_pairs) < 80:
                    oof_pairs.append({"actual": round(actual, 2), "predicted": round(pred, 2)})
            fold_rmsles.append(math.sqrt(sq_log / len(X_va)))

        self.means, self.stds, self.weights, self.bias = self._fit_ridge(rows_X, rows_y_log)
        cv_rmsle = sum(fold_rmsles) / len(fold_rmsles)
        mean_y = sum(rows_y) / len(rows_y)
        mae = sum(abs_errors) / len(abs_errors)
        residual_std_log = max(0.05, sum(residual_logs) / len(residual_logs))

        self.metrics = {
            "total_policies": len(rows_X),
            "cv_folds": 5,
            "cv_rmsle": round(cv_rmsle, 4),
            "cv_mae": round(mae, 2),
            "mean_premium": round(mean_y, 2),
            "fold_rmsles": [round(v, 4) for v in fold_rmsles],
            "residual_std_log": round(residual_std_log, 4),
            "oof_sample": oof_pairs[:45],
            "top_coefficients": sorted(
                [{"feature": k, "weight": round(v, 4)} for k, v in zip(FEATURE_NAMES, self.weights)],
                key=lambda item: abs(item["weight"]),
                reverse=True,
            )[:7],
        }
        self.tier_benchmarks = [
            {
                "policy_type": k,
                "count": len(vals),
                "avg_premium": round(sum(vals) / len(vals), 2),
            }
            for k, vals in sorted(tier_sums.items())
        ]
        self.trained = True

    def quote(self, profile: dict[str, Any]) -> dict[str, Any]:
        if not self.trained:
            raise RuntimeError("Actuarial model is not trained.")
        raw_vec = _featurize(profile)
        std_vec = [(v - m) / s for v, m, s in zip(raw_vec, self.means, self.stds)]
        contribs = [(FEATURE_NAMES[i], self.weights[i] * std_vec[i]) for i in range(len(FEATURE_NAMES))]
        pred_log = self.bias + sum(c[1] for c in contribs)
        pred_prem = round(max(120.0, math.expm1(pred_log)), 2)

        sig_log = max(0.08, self.metrics.get("residual_std_log", 0.12))
        low_ci = round(max(100.0, math.expm1(pred_log - 1.64 * sig_log)), 2)
        high_ci = round(max(pred_prem, math.expm1(pred_log + 1.64 * sig_log)), 2)

        if pred_prem >= 1150.0:
            risk_tier = "HIGH_RISK"
        elif pred_prem >= 760.0:
            risk_tier = "STANDARD_PLUS"
        else:
            risk_tier = "PREFERRED"

        top_drivers = [
            {"feature": name, "log_impact": round(val, 4)}
            for name, val in sorted(contribs, key=lambda item: abs(item[1]), reverse=True)[:4]
        ]
        return {
            "predicted_premium": pred_prem,
            "lower_bound_ci": low_ci,
            "upper_bound_ci": high_ci,
            "risk_tier": risk_tier,
            "top_drivers": top_drivers,
        }
