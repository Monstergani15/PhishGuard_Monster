import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import auc, brier_score_loss, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from src.conformal import compute_ece, conformal_predict_set, fit_conformal_quantile
from src.features import extract_url_features, features_to_vector, get_registered_domain

WEIGHTS = {
    "xgboost": 0.35,
    "random_forest": 0.30,
    "extra_trees": 0.25,
    "logistic_regression": 0.10,
}


def load_dataset(data_path: str, sample_size: int | None):
    df = pd.read_csv(data_path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.dropna(subset=["url", "label"]).drop_duplicates(subset=["url"])

    if "phiusiil" in Path(data_path).name.lower():
        df["label"] = 1 - df["label"].astype(int)
        print("PhiUSIIL detected: flipped labels (1 = Phishing, 0 = Legitimate).")
    else:
        df["label"] = df["label"].astype(int)

    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)

    df["domain_group"] = df["url"].apply(get_registered_domain)
    return df["url"].reset_index(drop=True), df["label"].values, df["domain_group"].values


def main(data_path: str, out_dir: str, sample_size: int | None, alpha: float):
    urls, y, groups = load_dataset(data_path, sample_size)
    print(f"Loaded {len(urls)} URLs across {len(set(groups))} unique domains.")

    print("Extracting advanced URL & deception features...")
    X = np.vstack([features_to_vector(extract_url_features(u)) for u in urls])

    # 1. Domain-Disjoint Split: 70% Train | 15% Conformal Calibration | 15% Test
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    train_idx, temp_idx = next(gss1.split(X, y, groups))

    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    cal_rel, test_rel = next(gss2.split(X[temp_idx], y[temp_idx], groups[temp_idx]))
    cal_idx, test_idx = temp_idx[cal_rel], temp_idx[test_rel]

    X_train, y_train = X[train_idx], y[train_idx]
    X_cal, y_cal = X[cal_idx], y[cal_idx]
    X_test, y_test = X[test_idx], y[test_idx]

    models = {
        "logistic_regression": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)),
        ]),
        "random_forest": RandomForestClassifier(
            n_estimators=200, max_depth=18, class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "extra_trees": ExtraTreesClassifier(
            n_estimators=200, max_depth=18, class_weight="balanced", n_jobs=-1, random_state=42
        ),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.08,
            subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42
        ),
    }

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    cal_probs_ens = np.zeros(len(y_cal))
    test_probs_ens = np.zeros(len(y_test))

    print("\n--- Domain-Disjoint Evaluation (Leakage-Free) ---")
    for name, base_model in models.items():
        cal_model = CalibratedClassifierCV(base_model, method="isotonic", cv=cv)
        cal_model.fit(X_train, y_train)
        joblib.dump(cal_model, out_path / f"{name}.joblib")

        p_cal = cal_model.predict_proba(X_cal)[:, 1]
        p_test = cal_model.predict_proba(X_test)[:, 1]
        cal_probs_ens += p_cal * WEIGHTS[name]
        test_probs_ens += p_test * WEIGHTS[name]

        roc = roc_auc_score(y_test, p_test)
        prec, rec, _ = precision_recall_curve(y_test, p_test)
        pr_auc = auc(rec, prec)
        f1 = f1_score(y_test, (p_test >= 0.5).astype(int))
        brier = brier_score_loss(y_test, p_test)
        ece = compute_ece(y_test, p_test)
        print(f"[{name:20s}] ROC-AUC: {roc:.4f} | PR-AUC: {pr_auc:.4f} | F1: {f1:.4f} | Brier: {brier:.4f} | ECE: {ece:.4f}")

    # 2. Fit Split Conformal Prediction Quantile on Held-Out Calibration Set
    q_hat = fit_conformal_quantile(y_cal, cal_probs_ens, alpha=alpha)

    # 3. Evaluate Selective Risk-Coverage on Test Set
    sets = [conformal_predict_set(p, q_hat)[0] for p in test_probs_ens]
    singleton_mask = np.array([len(s) == 1 for s in sets])
    coverage = float(np.mean(singleton_mask))
    sel_preds = np.array([s[0] for s, m in zip(sets, singleton_mask) if m])
    sel_acc = float(np.mean(sel_preds == y_test[singleton_mask])) if np.any(singleton_mask) else 0.0

    print("\n--- Conformal Ensemble Summary ---")
    print(f"Target Error Rate (alpha): {alpha:.2f} | Calibrated Quantile (q_hat): {q_hat:.4f}")
    print(f"Singleton Coverage: {coverage*100:.2f}% | Selective Accuracy on Decided Cases: {sel_acc*100:.2f}%")

    with open(out_path / "conformal_meta.json", "w") as f:
        json.dump({"alpha": alpha, "q_hat": q_hat, "coverage": coverage, "selective_accuracy": sel_acc}, f, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/PhiUSIIL_Phishing_URL_Dataset.csv")
    parser.add_argument("--out", type=str, default="models")
    parser.add_argument("--sample", type=int, default=30000)
    parser.add_argument("--alpha", type=float, default=0.05)
    args = parser.parse_args()
    main(args.data, args.out, args.sample if args.sample > 0 else None, args.alpha)
