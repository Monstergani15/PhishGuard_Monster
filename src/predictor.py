import json
from pathlib import Path
from urllib.parse import urlparse
import joblib
import numpy as np
import tldextract
from src.conformal import conformal_predict_set
from src.features import extract_url_features, features_to_vector

WEIGHTS = {
    "xgboost": 0.35,
    "random_forest": 0.30,
    "extra_trees": 0.25,
    "logistic_regression": 0.10,
}

TRUSTED_TLDS = {"gov.in", "nic.in", "gov", "edu", "ac.in", "edu.in"}


class PhishGuardConformalEnsemble:
    def __init__(self, models_dir: str = "models"):
        self.models_dir = Path(models_dir)
        self.models = {}
        for name in WEIGHTS:
            p = self.models_dir / f"{name}.joblib"
            if p.exists():
                self.models[name] = joblib.load(p)

        meta_path = self.models_dir / "conformal_meta.json"
        if meta_path.exists():
            meta = json.loads(meta_path.read_text())
            self.q_hat = float(meta["q_hat"])
            self.alpha = float(meta["alpha"])
        else:
            self.q_hat, self.alpha = 0.60, 0.05

    def _score_vector(self, vec: np.ndarray) -> tuple[float, dict, float]:
        probs = {}
        w_sum, w_tot = 0.0, 0.0
        for name, model in self.models.items():
            p = float(model.predict_proba(vec)[0, 1])
            probs[name] = round(p, 4)
            w_sum += p * WEIGHTS[name]
            w_tot += WEIGHTS[name]
        return w_sum / w_tot, probs, float(np.std(list(probs.values())))

    def predict_url(self, url: str, redirect_hops: int = 0) -> dict:
        if not self.models:
            raise RuntimeError("No models found. Run train_research.py first.")

        feats = extract_url_features(url)
        full_vec = features_to_vector(feats).reshape(1, -1)
        full_prob, probs, disagreement = self._score_vector(full_vec)

        # Dual-Granularity Host-Only Score (mitigates QR Base64/JWT login token false positives)
        parsed = urlparse(url if url.startswith(("http://", "https://")) else "http://" + url)
        host_url = f"{parsed.scheme}://{parsed.netloc}"
        host_feats = extract_url_features(host_url)
        host_prob, _, _ = self._score_vector(features_to_vector(host_feats).reshape(1, -1))

        reasons, boost = [], 0.0
        if feats["is_typosquat"]:
            boost += 0.18
            reasons.append(f"Brand typosquatting detected ({feats['typosquat_brand']})")
        if feats["brand_in_subdomain"]:
            boost += 0.15
            reasons.append("Target brand name abused inside subdomain")
        if feats["is_punycode"]:
            boost += 0.20
            reasons.append("Punycode/IDN homograph attack")
        if feats["has_ip"]:
            boost += 0.15
            reasons.append("Raw IP address used as host")
        if redirect_hops >= 2:
            boost += 0.12
            reasons.append(f"Hidden multi-hop redirect chain ({redirect_hops} hops)")

        final_prob = min(1.0, full_prob + boost)

        # Institutional TLD guardrail for authenticated QR tokens
        ext = tldextract.extract(url)
        if (
            ext.suffix.lower() in TRUSTED_TLDS
            and feats["has_https"] == 1
            and feats["is_punycode"] == 0
            and feats["has_ip"] == 0
        ):
            final_prob = min(final_prob, host_prob * 0.25)
            reasons.append(f"Verified institutional TLD (.{ext.suffix}) — dual-granularity host score applied")

        pred_set, verdict = conformal_predict_set(final_prob, self.q_hat)
        if disagreement > 0.25:
            verdict = "MANUAL_REVIEW"
            pred_set = [0, 1]

        return {
            "url": url,
            "verdict": verdict,
            "conformal_set": pred_set,
            "alpha": self.alpha,
            "final_probability": round(final_prob, 4),
            "host_only_probability": round(host_prob, 4),
            "model_disagreement": round(disagreement, 4),
            "per_model": probs,
            "reasons": reasons,
        }
