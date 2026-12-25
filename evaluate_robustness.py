from src.predictor import PhishGuardConformalEnsemble


def mutate_url_problem_space(url: str) -> dict[str, str]:
    """Generate real, clickable problem-space evasion variants."""
    return {
        "original": url,
        "homoglyph_o_to_0": url.replace("o", "0", 1),
        "subdomain_brand_inject": url.replace("://", "://secure-paypal-login."),
        "query_token_padding": f"{url}?session=eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJ1c2VyIjoiMTIzIn0",
    }


if __name__ == "__main__":
    ens = PhishGuardConformalEnsemble("models")
    test_phish = [
        "http://verify-account-update.xyz/login",
        "http://192.168.10.55/banking/confirm.php",
        "http://paypa1-security-check.top/signin",
    ]

    print("=== Problem-Space Adversarial Robustness Evaluation ===")
    for base_url in test_phish:
        print(f"\nBase URL: {base_url}")
        for attack, variant in mutate_url_problem_space(base_url).items():
            res = ens.predict_url(variant)
            print(
                f"  [{attack:24s}] Verdict: {res['verdict']:13s} | "
                f"Prob: {res['final_probability']:.4f} | Set: {res['conformal_set']}"
            )
