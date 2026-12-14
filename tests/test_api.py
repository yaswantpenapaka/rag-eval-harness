from fastapi.testclient import TestClient

from rag_eval.api.app import app

client = TestClient(app)


def test_health() -> None:
    assert client.get("/health").json() == {"status": "ok"}


def test_unknown_config_and_run_are_404() -> None:
    assert client.post("/runs", json={"config": "does_not_exist"}).status_code == 404
    assert client.get("/runs/nope").status_code == 404
