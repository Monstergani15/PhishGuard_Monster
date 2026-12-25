import argparse
from pathlib import Path
import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import calibration_curve
from sklearn.metrics import auc, precision_recall_curve, roc_curve
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBClassifier

from src.conformal import conformal_predict_set, fit_conformal_quantile
from src.features import FEATURE_NAMES, extract_url_features, features_to_vector, get_registered_domain

WEIGHTS = {"xgboost": 0.35, "random_forest": 0.30, "extra_trees": 0.25, "logistic_regression": 0.10}


def main(data_path: str, models_dir: str, sample_size: int | None):
    out_dir = Path("results/figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)
    df.columns = [c.strip().lower() for c in df.columns]
    df = df.dropna(subset=["url", "label"]).drop_duplicates(subset=["url"])
    if "phiusiil" in Path(data_path).name.lower():
        df["label"] = 1 - df["label"].astype(int)
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)

    groups = df["url"].apply(get_registered_domain).values
    y = df["label"].values
    X = np.vstack([features_to_vector(extract_url_features(u)) for u in df["url"]])

    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=42)
    tr_idx, tmp_idx = next(gss1.split(X, y, groups))
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=42)
    cal_rel, te_rel = next(gss2.split(X[tmp_idx], y[tmp_idx], groups[tmp_idx]))
    cal_idx, te_idx = tmp_idx[cal_rel], tmp_idx[te_rel]

    X_cal, y_cal = X[cal_idx], y[cal_idx]
    X_te, y_te = X[te_idx], y[te_idx]

    models_path = Path(models_dir)
    model_probs = {}
    ens_cal, ens_te = np.zeros(len(y_cal)), np.zeros(len(y_te))

    for name, w in WEIGHTS.items():
        m = joblib.load(models_path / f"{name}.joblib")
        p_cal = m.predict_proba(X_cal)[:, 1]
        p_te = m.predict_proba(X_te)[:, 1]
        model_probs[name] = p_te
        ens_cal += p_cal * w
        ens_te += p_te * w
    model_probs["conformal_ensemble"] = ens_te

    # --- Figure 1: ROC & PR Curves ---
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, probs in model_probs.items():
        fpr, tpr, _ = roc_curve(y_te, probs)
        prec, rec, _ = precision_recall_curve(y_te, probs)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={auc(fpr, tpr):.4f})")
        axes[1].plot(rec, prec, label=f"{name} (PR={auc(rec, prec):.4f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set(title="ROC Curve (Domain-Disjoint)", xlabel="False Positive Rate", ylabel="True Positive Rate")
    axes[1].set(title="Precision-Recall Curve", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "fig1_roc_pr_curves.png", dpi=300)
    plt.close()

    # --- Figure 2: Reliability / Calibration Curve ---
    plt.figure(figsize=(6, 5))
    for name, probs in model_probs.items():
        frac_pos, mean_pred = calibration_curve(y_te, probs, n_bins=10)
        plt.plot(mean_pred, frac_pos, marker="o", label=name)
    plt.plot([0, 1], [0, 1], "k--", label="Perfect Calibration")
    plt.title("Reliability Diagram (Isotonic Calibration)")
    plt.xlabel("Mean Predicted Probability")
    plt.ylabel("Fraction of Positives")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "fig2_calibration_reliability.png", dpi=300)
    plt.close()

    # --- Figure 3: Conformal Risk-Coverage Curve ---
    alphas = np.linspace(0.01, 0.20, 15)
    coverages, risks = [], []
    for a in alphas:
        q = fit_conformal_quantile(y_cal, ens_cal, alpha=float(a))
        sets = [conformal_predict_set(p, q)[0] for p in ens_te]
        mask = np.array([len(s) == 1 for s in sets])
        coverages.append(np.mean(mask) * 100)
        err = 1.0 - np.mean([s[0] == yt for s, yt, m in zip(sets, y_te, mask) if m]) if np.any(mask) else 0.0
        risks.append(err * 100)

    plt.figure(figsize=(6, 5))
    plt.plot(coverages, risks, marker="s", color="#2563eb", linewidth=2)
    plt.title("Conformal Selective Prediction: Risk-Coverage Curve")
    plt.xlabel("Singleton Coverage (%)")
    plt.ylabel("Selective Error Rate (%)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "fig3_conformal_risk_coverage.png", dpi=300)
    plt.close()

    # --- Figure 4: SHAP Global Explainability (XGBoost) ---
    xgb_explain = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss", random_state=42
    )
    xgb_explain.fit(X[tr_idx], y[tr_idx])
    explainer = shap.TreeExplainer(xgb_explain)
    X_shap = pd.DataFrame(X_te[:1000], columns=FEATURE_NAMES)
    shap_values = explainer.shap_values(X_shap)

    plt.figure()
    shap.summary_plot(shap_values, X_shap, show=False, max_display=15)
    plt.tight_layout()
    plt.savefig(out_dir / "fig4_shap_summary.png", dpi=300, bbox_inches="tight")
    plt.close()

    print(f"All 4 publication figures (300 DPI) saved to: {out_dir.resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/PhiUSIIL_Phishing_URL_Dataset.csv")
    parser.add_argument("--models", type=str, default="models")
    parser.add_argument("--sample", type=int, default=30000)
    args = parser.parse_args()
    main(args.data, args.models, args.sample if args.sample > 0 else None)
