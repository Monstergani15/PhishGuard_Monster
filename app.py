import os
import tempfile
from flask import Flask, jsonify, render_template, request
from src.predictor import PhishGuardConformalEnsemble
from src.qr_multimodal import classify_payload, decode_qr_multimodal, expand_redirects

app = Flask(__name__)
ensemble = PhishGuardConformalEnsemble(models_dir="models")


def _analyze_qr_file(qr_file):
    """Shared helper for both uploaded QR images and live webcam frames."""
    result, qr_info, error = None, None, None
    with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
        qr_file.save(tmp.name)
        tmp_path = tmp.name
    try:
        decoded = decode_qr_multimodal(tmp_path)
        if not decoded["decoded"]:
            error = decoded["error"]
            qr_info = {"structural_features": decoded.get("structural_features")}
        else:
            payload = decoded["payload"]
            p_info = classify_payload(payload)
            qr_info = {**decoded, **p_info}
            if p_info["type"] == "URL":
                redir = expand_redirects(payload)
                qr_info["redirects"] = redir
                result = ensemble.predict_url(
                    redir["final_url"], redirect_hops=redir["hops"]
                )
    finally:
        os.remove(tmp_path)
    return qr_info, result, error


@app.route("/", methods=["GET", "POST"])
def index():
    result, qr_info, error = None, None, None

    if request.method == "POST":
        url_input = request.form.get("url", "").strip()
        qr_file = request.files.get("qr_image")

        try:
            if qr_file and qr_file.filename:
                qr_info, result, error = _analyze_qr_file(qr_file)
            elif url_input:
                redir = expand_redirects(url_input)
                result = ensemble.predict_url(
                    redir["final_url"], redirect_hops=redir["hops"]
                )
            else:
                error = "Please enter a URL or upload a QR code image."
        except Exception as e:
            error = str(e)

    return render_template("index.html", result=result, qr_info=qr_info, error=error)


@app.route("/scan-webcam", methods=["POST"])
def scan_webcam():
    """Receives a live webcam frame, decodes QR, and returns JSON verdict."""
    frame = request.files.get("frame")
    if not frame:
        return jsonify({"decoded": False, "error": "No frame received."}), 400
    try:
        qr_info, result, error = _analyze_qr_file(frame)
        return jsonify({
            "decoded": bool(qr_info and qr_info.get("decoded")),
            "qr_info": qr_info,
            "result": result,
            "error": error,
        })
    except Exception as e:
        return jsonify({"decoded": False, "error": str(e)}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
