import argparse
import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import auc, brier_score_loss, f1_score, precision_recall_curve, roc_auc_score

from src.conformal import compute_ece, conformal_predict_set
from src.features import extract_url_features, features_to_vector

WEIGHTS = {
    "xgboost": 0.35,
    "random_forest": 0.30,
    "extra_trees": 0.25,
    "logistic_regression": 0.10,
}


def load_external_csv(path: str, sample_size: int | None):
    df = pd.read_csv(path, encoding="latin1", on_bad_lines="skip", low_memory=False)
    df.columns = [c.strip().lower() for c in df.columns]

    url_col = next((c for c in ["url", "domain"] if c in df.columns), None)
    lbl_col = next((c for c in ["label", "result", "status"] if c in df.columns), None)
    if not url_col or not lbl_col:
        raise ValueError(f"Could not detect URL/label columns in {list(df.columns)}")

    df = df.dropna(subset=[url_col, lbl_col]).drop_duplicates(subset=[url_col])

    # Normalize string or numeric labels to 1 = Phishing, 0 = Legitimate
    if df[lbl_col].dtype == object:
        y = df[lbl_col].astype(str).str.lower().isin(["phishing", "malicious", "1", "bad"]).astype(int).values
    else:
        y = df[lbl_col].astype(int).values

    df = df.assign(_y=y)
    if sample_size and sample_size < len(df):
        df = df.sample(n=sample_size, random_state=42)

    return df[url_col].astype(str).reset_index(drop=True), df["_y"].values


def main(external_path: str, models_dir: str, sample_size: int | None):
    urls, y = load_external_csv(external_path, sample_size)
    print(f"Loaded {len(urls)} external URLs | Phishing: {y.sum()} | Legitimate: {(y == 0).sum()}")

    X = np.vstack([features_to_vector(extract_url_features(u)) for u in urls])
    models_path = Path(models_dir)
    meta = json.loads((models_path / "conformal_meta.json").read_text())
    q_hat = float(meta["q_hat"])

    rows = []
    ens_probs = np.zeros(len(y))

    for name, w in WEIGHTS.items():
        model = joblib.load(models_path / f"{name}.joblib")
        probs = model.predict_proba(X)[:, 1]
        ens_probs += probs * w

        roc = roc_auc_score(y, probs)
        prec, rec, _ = precision_recall_curve(y, probs)
        rows.append({
            "Model": name,
            "ROC-AUC": round(roc, 4),
            "PR-AUC": round(auc(rec, prec), 4),
            "F1": round(f1_score(y, (probs >= 0.5).astype(int)), 4),
            "Brier": round(brier_score_loss(y, probs), 4),
            "ECE": round(compute_ece(y, probs), 4),
        })

    # Conformal Ensemble on External Dataset
    sets = [conformal_predict_set(p, q_hat)[0] for p in ens_probs]
    mask = np.array([len(s) == 1 for s in sets])
    cov = float(np.mean(mask))
    sel_acc = float(np.mean([s[0] == yt for s, yt, m in zip(sets, y, mask) if m])) if np.any(mask) else 0.0

    roc_e = roc_auc_score(y, ens_probs)
    prec_e, rec_e, _ = precision_recall_curve(y, ens_probs)
    rows.append({
        "Model": "conformal_ensemble",
        "ROC-AUC": round(roc_e, 4),
        "PR-AUC": round(auc(rec_e, prec_e), 4),
        "F1": round(f1_score(y, (ens_probs >= 0.5).astype(int)), 4),
        "Brier": round(brier_score_loss(y, ens_probs), 4),
        "ECE": round(compute_ece(y, ens_probs), 4),
    })

    res_df = pd.DataFrame(rows)
    Path("results").mkdir(exist_ok=True)
    res_df.to_csv("results/table_cross_dataset.csv", index=False)
    print("\n=== Zero-Shot Cross-Dataset Generalization ===")
    print(res_df.to_string(index=False))
    print(f"\nConformal OOD Coverage: {cov*100:.2f}% | Selective Accuracy on Decided Cases: {sel_acc*100:.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--external", type=str, default="data/urlset.csv", help="Path to external CSV (e.g., data/urlset.csv)")
    parser.add_argument("--models", type=str, default="models")
    parser.add_argument("--sample", type=int, default=15000)
    args = parser.parse_args()
    main(args.external, args.models, args.sample if args.sample > 0 else None)
