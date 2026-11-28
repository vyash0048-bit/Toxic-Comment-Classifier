import pytest
import flask_app
from src.ToxicCommentClassifier.utils.text_utils import LABELS


class FakePredictionPipeline:
    available_models = ["lr", "bilstm"]

    def predict_detailed(self, text: str, model_type: str = "lr") -> dict:
        probs = {label: (0.85 if label == "toxic" else 0.05) for label in LABELS}
        thresholds = {label: 0.5 for label in LABELS}
        flagged = {label: probs[label] >= thresholds[label] for label in LABELS}
        return {
            "probabilities": probs,
            "thresholds": thresholds,
            "flagged": flagged,
            "is_toxic": any(flagged.values()),
        }


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(flask_app, "prediction_pipeline", FakePredictionPipeline())
    flask_app.app.config["TESTING"] = True
    with flask_app.app.test_client() as test_client:
        yield test_client


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["status"] == "healthy"
    assert data["models"] == ["lr", "bilstm"]


def test_models_endpoint(client):
    resp = client.get("/models")
    assert resp.status_code == 200
    assert resp.get_json() == {"models": ["lr", "bilstm"]}


def test_predict_valid_request(client):
    resp = client.post("/predict", json={"text": "You are terrible", "model": "lr"})
    assert resp.status_code == 200
    data = resp.get_json()
    assert data["model"] == "lr"
    assert data["is_toxic"] is True
    assert set(data["predictions"].keys()) == set(LABELS)
    assert set(data["thresholds"].keys()) == set(LABELS)
    assert data["flagged"]["toxic"] is True


def test_predict_empty_text(client):
    resp = client.post("/predict", json={"text": "   ", "model": "lr"})
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_malformed_or_missing_json(client):
    resp = client.post("/predict", data="not-json", content_type="text/plain")
    assert resp.status_code == 400
    assert "error" in resp.get_json()


def test_predict_exceeds_max_length(client):
    long_text = "a" * (flask_app.MAX_COMMENT_LENGTH + 1)
    resp = client.post("/predict", json={"text": long_text, "model": "lr"})
    assert resp.status_code == 400
    assert "maximum" in resp.get_json()["error"].lower()


def test_predict_invalid_model(client):
    resp = client.post("/predict", json={"text": "hello", "model": "gpt"})
    assert resp.status_code == 400
    assert "not available" in resp.get_json()["error"].lower()
