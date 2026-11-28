import os
from flask import Flask, request, jsonify, render_template
from src.ToxicCommentClassifier.pipeline.prediction_pipeline import PredictionPipeline
from src.ToxicCommentClassifier.logger import logger

MAX_COMMENT_LENGTH = int(os.environ.get("MAX_COMMENT_LENGTH", 5000))

app = Flask(__name__)

# Initialize the pipeline globally so models are loaded only once at startup
prediction_pipeline = PredictionPipeline()


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/health", methods=["GET"])
def health():
    """Return service health and loaded model availability."""
    return jsonify({
        "status": "healthy",
        "models": prediction_pipeline.available_models,
    }), 200


@app.route("/models", methods=["GET"])
def available_models():
    """Return the list of available model types."""
    return jsonify({"models": prediction_pipeline.available_models}), 200


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify({"error": "Invalid or missing JSON payload"}), 400

        text = data.get("text")
        model_type = data.get("model", "lr")

        if not isinstance(text, str) or not text.strip():
            return jsonify({"error": "Empty or invalid text provided"}), 400

        if len(text) > MAX_COMMENT_LENGTH:
            return jsonify({
                "error": f"Text exceeds maximum allowed length of {MAX_COMMENT_LENGTH} characters"
            }), 400

        if not isinstance(model_type, str) or model_type not in prediction_pipeline.available_models:
            return jsonify({
                "error": (
                    f"Model '{model_type}' is not available. "
                    f"Available: {prediction_pipeline.available_models}"
                )
            }), 400

        details = prediction_pipeline.predict_detailed(text, model_type=model_type)

        return jsonify({
            "text": text,
            "model": model_type,
            "predictions": details["probabilities"],
            "thresholds": details["thresholds"],
            "flagged": details["flagged"],
            "is_toxic": details["is_toxic"],
        }), 200
    except Exception:
        logger.exception("Unhandled error during /predict request")
        return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
