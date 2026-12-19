from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health():
    r = client.get("/api/health")
    assert r.status_code == 200
    assert "linear_svm" in r.json()["models_loaded"]


def test_predict_fake_example():
    text = ("This is well made, and looks nice and sleek.  I will definitely be buying this again."
            "Great product. Great price. I am a small dog, and this collar is very large.")
    r = client.post("/api/predict", json={"text": text})
    body = r.json()
    assert r.status_code == 200
    assert body["label"] == "fake"
    assert 0.5 <= body["fake_probability"] <= 1
    assert body["highlights"] and body["top_terms"]


def test_predict_real_example():
    text = ("The directions for assembly were rather vague. It took me longer than necessary "
            "to put it together due to the poor directions.")
    assert client.post("/api/predict", json={"text": text}).json()["label"] == "real"


def test_batch_and_errors():
    r = client.post("/api/predict/batch", json={"reviews": ["great product", "works fine but the lid broke"]})
    assert r.status_code == 200 and len(r.json()) == 2
    assert client.post("/api/predict", json={"text": "!!!!"}).status_code == 422
    assert client.post("/api/predict", json={"text": "good stuff", "model": "nope"}).status_code == 404
