import ipaddress
import socket
from urllib.parse import urlparse
import cv2
import numpy as np
import requests
from PIL import Image

try:
    import zxingcpp
except ImportError:
    zxingcpp = None


def _is_public_host(url: str) -> bool:
    try:
        host = urlparse(url).hostname
        if not host:
            return False
        ip = ipaddress.ip_address(socket.gethostbyname(host))
        return not (ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved)
    except Exception:
        return False


def _load_image_clean(image_path: str) -> np.ndarray | None:
    try:
        pil_img = Image.open(image_path)
        if pil_img.mode in ("RGBA", "LA") or (pil_img.mode == "P" and "transparency" in pil_img.info):
            rgba = pil_img.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            pil_img = Image.alpha_composite(bg, rgba).convert("RGB")
        else:
            pil_img = pil_img.convert("RGB")
        img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
        return cv2.copyMakeBorder(img, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    except Exception:
        return None


def extract_qr_structural_features(img: np.ndarray) -> dict:
    """Pre-scan visual/structural features of the QR code image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)

    # Dark module density (higher density = higher QR version / longer hidden payload)
    dark_ratio = float(np.mean(bw == 0))

    # Color stylization score (detects colored/branded QR codes)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    color_saturation_mean = float(np.mean(hsv[:, :, 1]) / 255.0)

    # Sharpness (Laplacian variance — detects blurry/re-photographed sticker QR codes)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

    # Edge density (structural complexity)
    edges = cv2.Canny(gray, 100, 200)
    edge_density = float(np.mean(edges > 0))

    return {
        "qr_dark_module_ratio": round(dark_ratio, 4),
        "qr_color_stylization": round(color_saturation_mean, 4),
        "qr_sharpness_laplacian": round(sharpness, 2),
        "qr_edge_density": round(edge_density, 4),
    }


def decode_qr_multimodal(image_path: str) -> dict:
    img = _load_image_clean(image_path)
    if img is None:
        return {"decoded": False, "error": "Could not read image file."}

    structural = extract_qr_structural_features(img)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 160, 255, cv2.THRESH_BINARY)

    if zxingcpp is not None:
        for candidate in (img, bw):
            results = zxingcpp.read_barcodes(candidate)
            for r in results:
                if r.text:
                    return {
                        "decoded": True,
                        "payload": r.text.strip(),
                        "decode_method": "zxing_cpp",
                        "structural_features": structural,
                    }

    detector = cv2.QRCodeDetector()
    for method, cand in [("raw", img), ("bw_160", bw)]:
        data, _, _ = detector.detectAndDecode(cand)
        if data:
            return {
                "decoded": True,
                "payload": data.strip(),
                "decode_method": method,
                "structural_features": structural,
            }

    return {"decoded": False, "error": "No readable QR code detected.", "structural_features": structural}


def classify_payload(payload: str) -> dict:
    low = payload.lower()
    if low.startswith(("http://", "https://", "www.")):
        return {"type": "URL", "note": "Web URL — scanning with Dual-Channel Conformal Ensemble."}
    if low.startswith("upi://"):
        return {"type": "UPI_PAYMENT", "note": "Payment link — verify payee VPA carefully."}
    if low.startswith("wifi:"):
        return {"type": "WIFI_CONFIG", "note": "Wi-Fi auto-connect — possible Evil Twin AP."}
    if low.startswith(("javascript:", "data:", "vbscript:")):
        return {"type": "EXECUTABLE_URI", "note": "High Risk — embedded script URI."}
    if low.startswith(("smsto:", "sms:", "tel:", "mailto:")):
        return {"type": "COMMUNICATION", "note": "Triggers SMS/Call/Email — check for social engineering."}
    return {"type": "TEXT", "note": "Plain text or custom deep link."}


def expand_redirects(url: str, max_hops: int = 5, timeout: float = 3.0) -> dict:
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    chain, curr = [url], url
    try:
        for _ in range(max_hops):
            if not _is_public_host(curr):
                return {"chain": chain, "final_url": curr, "hops": len(chain) - 1, "ssrf_blocked": True}
            r = requests.head(curr, allow_redirects=False, timeout=timeout, headers={"User-Agent": "PhishGuard/2.0"})
            if r.is_redirect or r.is_permanent_redirect:
                nxt = r.headers.get("Location")
                if not nxt:
                    break
                if nxt.startswith("/"):
                    p = urlparse(curr)
                    nxt = f"{p.scheme}://{p.netloc}{nxt}"
                chain.append(nxt)
                curr = nxt
            else:
                break
    except Exception as e:
        return {"chain": chain, "final_url": curr, "hops": len(chain) - 1, "error": str(e)}
    return {"chain": chain, "final_url": curr, "hops": len(chain) - 1, "ssrf_blocked": False}
