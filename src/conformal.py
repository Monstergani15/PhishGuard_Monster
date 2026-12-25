import numpy as np


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Expected Calibration Error (ECE) for publication reporting."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        if np.any(mask):
            acc = np.mean(y_true[mask])
            conf = np.mean(y_prob[mask])
            ece += np.mean(mask) * abs(acc - conf)
    return float(ece)


def fit_conformal_quantile(y_cal: np.ndarray, p_cal: np.ndarray, alpha: float = 0.05) -> float:
    """
    Split Conformal Prediction:
    Non-conformity score s_i = 1 - P(y_true | x_i).
    Returns finite-sample corrected (1 - alpha) quantile q_hat.
    """
    n = len(y_cal)
    true_probs = np.where(y_cal == 1, p_cal, 1.0 - p_cal)
    scores = 1.0 - true_probs
    level = np.ceil((n + 1) * (1.0 - alpha)) / n
    level = min(1.0, max(0.0, level))
    return float(np.quantile(scores, level, method="higher"))


def conformal_predict_set(prob_phishing: float, q_hat: float) -> tuple[list[int], str]:
    """
    Returns prediction set C(x) subset of {0, 1} and human verdict:
    - [0]    -> LEGITIMATE (guaranteed at level 1 - alpha)
    - [1]    -> PHISHING   (guaranteed at level 1 - alpha)
    - [0, 1] -> MANUAL_REVIEW (uncertain / OOD abstention)
    """
    p0 = 1.0 - prob_phishing
    p1 = prob_phishing
    pred_set = []
    if (1.0 - p0) <= q_hat:
        pred_set.append(0)
    if (1.0 - p1) <= q_hat:
        pred_set.append(1)

    if pred_set == [0]:
        return pred_set, "LEGITIMATE"
    if pred_set == [1]:
        return pred_set, "PHISHING"
    return [0, 1], "MANUAL_REVIEW"
