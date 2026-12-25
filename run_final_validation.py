import argparse
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import chi2
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import auc, brier_score_loss, f1_score, precision_recall_curve, roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold
from xgboost import XGBClassifier

from src.conformal import compute_ece
from src.features import FEATURE_NAMES, extract_url_features, features_to_vector, get_registered_domain
from src.predictor import PhishGuardConformalEnsemble

BASIC_LEXICAL_COLS = [
    "url_length", "host_length", "path_length", "query_length",
    "num_dots", "num_hyphens", "num_digits", "num_special",
    "digit_ratio", "has_ip", "has_at", "has_double_slash",
    "has_hex", "subdomain_count"
]


def load_data(path: str, sample_size: int | None):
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


def mcnemar_test(y_true, pred_a, pred_b):
    """Exact/continuity-corrected McNemar's test comparing two classifiers."""
    a_correct = (pred_a == y_true)
    b_correct = (pred_b == y_true)
    n01 = int(np.sum((~a_correct) & b_correct))  # A wrong, B right
    n10 = int(np.sum(a_correct & (~b_correct)))  # A right, B wrong
    if n01 + n10 == 0:
        return 0.0, 1.0, n01, n10
    stat = ((abs(n01 - n10) - 1) ** 2) / (n01 + n10)
    p_val = float(chi2.sf(stat, df=1))
    return stat, p_val, n01, n10


def eval_fold(X_tr, y_tr, X_te, y_te):
    base = XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.08,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        random_state=42, n_jobs=-1
    )
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    model = CalibratedClassifierCV(base, method="isotonic", cv=cv)
    model.fit(X_tr, y_tr)
    probs = model.predict_proba(X_te)[:, 1]
    preds = (probs >= 0.5).astype(int)

    prec, rec, _ = precision_recall_curve(y_te, probs)
    return {
        "roc_auc": roc_auc_score(y_te, probs),
        "pr_auc": auc(rec, prec),
        "f1": f1_score(y_te, preds),
        "brier": brier_score_loss(y_te, probs),
        "ece": compute_ece(y_te, probs),
    }, preds


def benchmark_latency(urls, n_runs: int = 500):
    ensemble = PhishGuardConformalEnsemble(models_dir="models")
    sample_urls = urls[:min(n_runs, len(urls))]
    times_ms = []
    for u in sample_urls:
        t0 = time.perf_counter()
        ensemble.predict_url(u, redirect_hops=0)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return float(np.mean(times_ms)), float(np.percentile(times_ms, 95))


def main(data_path: str, sample_size: int | None):
    urls, y, groups = load_data(data_path, sample_size)
    print(f"Loaded {len(urls)} URLs across {len(np.unique(groups))} unique domains.")
    print("Extracting 25 scheme-invariant features...")
    X_full = np.vstack([features_to_vector(extract_url_features(u)) for u in urls])
    basic_idx = [FEATURE_NAMES.index(c) for c in BASIC_LEXICAL_COLS]
    X_basic = X_full[:, basic_idx]

    gkf = GroupKFold(n_splits=5)
    basic_metrics, full_metrics = [], []
    all_y, all_pred_basic, all_pred_full = [], [], []

    print("\nRunning 5-Fold Domain-Disjoint GroupKFold...")
    for fold, (tr_idx, te_idx) in enumerate(gkf.split(X_full, y, groups), 1):
        m_basic, p_basic = eval_fold(X_basic[tr_idx], y[tr_idx], X_basic[te_idx], y[te_idx])
        m_full, p_full = eval_fold(X_full[tr_idx], y[tr_idx], X_full[te_idx], y[te_idx])
        basic_metrics.append(m_basic)
        full_metrics.append(m_full)
        all_y.append(y[te_idx])
        all_pred_basic.append(p_basic)
        all_pred_full.append(p_full)
        print(f"  Fold {fold} | Basic F1: {m_basic['f1']:.4f} | Full F1: {m_full['f1']:.4f} | Full ECE: {m_full['ece']:.4f}")

    def summarize(name, metrics_list):
        row = {"Model": name}
        for k in ["roc_auc", "pr_auc", "f1", "brier", "ece"]:
            vals = [m[k] for m in metrics_list]
            row[k.upper()] = f"{np.mean(vals):.4f} ± {np.std(vals):.4f}"
        return row

    summary_df = pd.DataFrame([
        summarize("XGBoost Basic Lexical (14 feats)", basic_metrics),
        summarize("XGBoost Full Deception+Token (25 feats)", full_metrics),
    ])

    stat, p_val, n01, n10 = mcnemar_test(
        np.concatenate(all_y), np.concatenate(all_pred_basic), np.concatenate(all_pred_full)
    )

    mean_ms, p95_ms = benchmark_latency(urls, n_runs=500)

    Path("results").mkdir(exist_ok=True)
    summary_df.to_csv("results/final_validation_summary.csv", index=False)

    print("\n=== 5-Fold Domain-Disjoint Summary (Mean ± Std) ===")
    print(summary_df.to_string(index=False))
    print(f"\n=== McNemar's Test (Basic 14 vs. Full 25 Features) ===")
    print(f"Basic Wrong / Full Right (n01): {n01} | Basic Right / Full Wrong (n10): {n10}")
    print(f"Chi2 Statistic: {stat:.4f} | p-value: {p_val:.3e} ({'SIGNIFICANT (p < 0.001)' if p_val < 0.001 else 'Check p-value'})")
    print(f"\n=== Real-Time Inference Latency (500 URLs) ===")
    print(f"Mean Latency: {mean_ms:.2f} ms/URL | 95th Percentile (P95): {p95_ms:.2f} ms/URL")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/PhiUSIIL_Phishing_URL_Dataset.csv")
    parser.add_argument("--sample", type=int, default=30000, help="Use 0 for full dataset")
    args = parser.parse_args()
    main(args.data, args.sample if args.sample > 0 else None)
