import math
import re
from urllib.parse import urlparse
import numpy as np
import tldextract

TARGET_BRANDS = [
    "google", "microsoft", "apple", "paypal", "amazon", "netflix",
    "facebook", "instagram", "whatsapp", "sbi", "hdfc", "icici",
    "paytm", "phonepe", "linkedin", "github", "dropbox", "digilocker"
]

RISKY_TLDS = {
    "xyz", "top", "club", "online", "site", "info", "ru", "tk",
    "ml", "ga", "cf", "gq", "work", "click", "zip", "mov"
}

URL_SHORTENERS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd",
    "buff.ly", "rb.gy", "cutt.ly", "shorturl.at", "tiny.cc"
}

SUSPICIOUS_KEYWORDS = [
    "login", "verify", "update", "secure", "account", "banking",
    "confirm", "signin", "wallet", "password", "kyc", "free", "bonus"
]

# Scheme-invariant ML features (has_https excluded to prevent cross-dataset shortcut learning)
FEATURE_NAMES = [
    "url_length", "host_length", "path_length", "query_length",
    "num_dots", "num_hyphens", "num_digits", "num_special",
    "digit_ratio", "has_ip", "has_at", "has_double_slash",
    "has_hex", "subdomain_count", "url_entropy", "domain_entropy",
    "path_entropy", "is_punycode", "is_shortener", "is_risky_tld",
    "is_typosquat", "brand_in_subdomain", "min_brand_dist",
    "keyword_hits", "has_base64_or_jwt"
]


def shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    probs = [text.count(c) / len(text) for c in set(text)]
    return -sum(p * math.log2(p) for p in probs)


def levenshtein(s1: str, s2: str) -> int:
    if len(s1) < len(s2):
        return levenshtein(s2, s1)
    if not s2:
        return len(s1)
    prev = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        curr = [i + 1]
        for j, c2 in enumerate(s2):
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + (c1 != c2)))
        prev = curr
    return prev[-1]


def check_brand_deception(domain: str, subdomain: str) -> tuple[int, int, str | None, int]:
    clean_dom = re.sub(r"[^a-z0-9]", "", domain.lower())
    clean_sub = re.sub(r"[^a-z0-9]", "", subdomain.lower())
    best_brand, min_dist = None, 99
    brand_in_sub = 0

    for brand in TARGET_BRANDS:
        if brand in clean_sub and brand != clean_dom:
            brand_in_sub = 1
        if clean_dom == brand:
            return 0, brand_in_sub, brand, 0
        d = levenshtein(clean_dom, brand)
        if d < min_dist:
            min_dist, best_brand = d, brand

    is_typo = int((1 <= min_dist <= 2) or (best_brand and best_brand in clean_dom and clean_dom != best_brand))
    return is_typo, brand_in_sub, (best_brand if is_typo else None), min_dist


def detect_base64_or_jwt(path_and_query: str) -> int:
    """Detect long Base64/JWT tokens common in QR login links."""
    if re.search(r"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}", path_and_query):
        return 1
    if re.search(r"[A-Za-z0-9+/_-]{32,}={0,2}", path_and_query):
        return 1
    return 0


def get_registered_domain(url: str) -> str:
    ext = tldextract.extract(str(url))
    return f"{ext.domain}.{ext.suffix}".lower() if ext.suffix else ext.domain.lower()


def extract_url_features(url: str) -> dict:
    raw = str(url).strip().rstrip("/")
    if not raw.startswith(("http://", "https://")):
        raw = "http://" + raw

    parsed = urlparse(raw)
    ext = tldextract.extract(raw)
    host = parsed.netloc.lower()
    domain = ext.domain.lower()
    suffix = ext.suffix.lower()
    subdomain = ext.subdomain.lower()
    path = (parsed.path or "").rstrip("/")
    query = parsed.query or ""
    path_query = f"{path}?{query}" if query else path

    num_digits = sum(c.isdigit() for c in raw)
    num_special = sum(raw.count(c) for c in ["?", "=", "&", "%", "_", "~"])
    is_typo, brand_in_sub, typo_brand, min_dist = check_brand_deception(domain, subdomain)
    keyword_hits = sum(1 for kw in SUSPICIOUS_KEYWORDS if kw in raw.lower())

    return {
        "url_length": len(raw),
        "host_length": len(host),
        "path_length": len(path),
        "query_length": len(query),
        "num_dots": raw.count("."),
        "num_hyphens": raw.count("-"),
        "num_digits": num_digits,
        "num_special": num_special,
        "digit_ratio": round(num_digits / max(len(raw), 1), 4),
        "has_https": int(parsed.scheme == "https"),  # metadata only (used by trusted-TLD guardrail)
        "has_ip": int(bool(re.fullmatch(r"(\d{1,3}\.){3}\d{1,3}", parsed.hostname or ""))),
        "has_at": int("@" in raw),
        "has_double_slash": int(raw.rfind("//") > 7),
        "has_hex": int(bool(re.search(r"%[0-9a-fA-F]{2}", raw))),
        "subdomain_count": len(subdomain.split(".")) if subdomain else 0,
        "url_entropy": round(shannon_entropy(raw), 4),
        "domain_entropy": round(shannon_entropy(domain), 4),
        "path_entropy": round(shannon_entropy(path_query), 4),
        "is_punycode": int("xn--" in host),
        "is_shortener": int(f"{domain}.{suffix}" in URL_SHORTENERS),
        "is_risky_tld": int(suffix in RISKY_TLDS),
        "is_typosquat": is_typo,
        "brand_in_subdomain": brand_in_sub,
        "min_brand_dist": min_dist,
        "keyword_hits": keyword_hits,
        "has_base64_or_jwt": detect_base64_or_jwt(path_query),
        "typosquat_brand": typo_brand,
    }


def features_to_vector(feat_dict: dict) -> np.ndarray:
    return np.array([feat_dict[k] for k in FEATURE_NAMES], dtype=np.float32)
