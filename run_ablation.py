import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import auc, brier_score_loss, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, StratifiedKFold
from xgboost import XGBClassifier

from src.conformal import compute_ece, conformal_predict_set, fit_conformal_quantile
from src.features import FEATURE_NAMES, extract_url_features, features_to_vector, get_registered_domain

BASIC_LEXICAL_COLS = [
    "url_length", "host_length", "path_length", "query_length",
    "num_dots", "num_hyphens", "num_digits", "num_special",
    "digit_ratio", "has_ip", "has_at", "has_double_slash",
    "has_hex", "subdomain_count"
]


def load_phiusiil(path: str, sample_size: int | None):
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.dropna(subset=["url", "label"]).drop_duplicates(subset=["url"])
    if "phiusiil" in Path(path).name.lower():
        df["label"] = 1 - df["label"].astype(int)
    else:
        df["label"] = df["label"].astype(int)
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)
    df["group"] = df["url"].apply(get_registered_domain)
    return df["url"].reset_index(drop=True), df["label"].values, df["group"].values


def evaluate_config(name: str, X_tr, y_tr, X_cal, y_cal, X_te, y_te, use_conformal: bool, alpha: float = 0.05):
    base = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    model = CalibratedClassifierCV(base, method="isotonic", cv=cv)
    model.fit(X_tr, y_tr)

    p_cal = model.predict_proba(X_cal)[:, 1]
    p_te = model.predict_proba(X_te)[:, 1]

    roc = roc_auc_score(y_te, p_te)
    prec, rec, _ = precision_recall_curve(y_te, p_te)
    pr_auc = auc(rec, prec)
    f1 = f1_score(y_te, (p_te >= 0.5).astype(int))
    brier = brier_score_loss(y_te, p_te)
    ece = compute_ece(y_te, p_te)

    coverage = 1.0
    sel_acc = float(np.mean((p_te >= 0.5).astype(int) == y_te))

    if use_conformal:
        q_hat = fit_conformal_quantile(y_cal, p_cal, alpha=alpha)
        sets = [conformal_predict_set(p, q_hat)[0] for p in p_te]
        mask = np.array([len(s) == 1 for s in sets])
        coverage = float(np.mean(mask))
        sel_preds = np.array([s[0] for s, m in zip(sets, mask) if m])
        sel_acc = float(np.mean(sel_preds == y_te[mask])) if np.any(mask) else 0.0

    return {
        "Configuration": name,
        "ROC-AUC": round(roc, 4),
        "PR-AUC": round(pr_auc, 4),
        "F1": round(f1, 4),
        "Brier": round(brier, 4),
        "ECE": round(ece, 4),
        "Coverage (%)": round(coverage * 100, 2),
        "Selective Accuracy (%)": round(sel_acc * 100, 2),
    }


def main(data_path: str, sample_size: int | None):
    urls, y, groups = load_phiusiil(data_path, sample_size)
    X_full = np.vstack([features_to_vector(extract_url_features(u)) for u in urls])
    basic_idx = [FEATURE_NAMES.index(c) for c in BASIC_LEXICAL_COLS]
    X_basic = X_full[:, basic_idx]

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, tmp_idx = next(gss1.split(X_full, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    cal_rel, te_rel = next(gss2.split(X_full[tmp_idx], y[tmp_idx], groups[tmp_idx]))
    cal_idx, te_idx = tmp_idx[cal_rel], tmp_idx[te_rel]

    rows = [
        evaluate_config("1. Basic Lexical Only (14 feats)", X_basic[tr_idx], y[tr_idx], X_basic[cal_idx], y[cal_idx], X_basic[te_idx], y[te_idx], False),
        evaluate_config("2. + Advanced Deception & Token (25 feats)", X_full[tr_idx], y[tr_idx], X_full[cal_idx], y[cal_idx], X_full[te_idx], y[te_idx], False),
        evaluate_config("3. + Conformal Selective Prediction (alpha=0.05)", X_full[tr_idx], y[tr_idx], X_full[cal_idx], y[cal_idx], X_full[te_idx], y[te_idx], True),
    ]

    res_df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    res_df.to_csv("results/table_ablation.csv", index=False)
    print("\n=== Ablation Study Results ===")
    print(res_df.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/PhiUSIIL_Phishing_URL_Dataset.csv")
    parser.add_argument("--sample", type=int, default=30000)
    args = parser.parse_args()
    main(args.data, args.sample if args.sample > 0 else None)
