import pytest

fastapi = pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from chronorag.server import create_app  # noqa: E402


def test_api(rag):
    client = TestClient(create_app(rag))
    assert client.get("/health").json()["status"] == "ok"
    r = client.post("/ask", json={"question": "How long is parental leave?", "today": "2026-12-17"})
    body = r.json()
    assert r.status_code == 200 and "16 weeks" in body["answer"] and body["conflicts"]
    t = client.get("/timeline/travel-policy/2.2").json()
    assert [v["version"] for v in t["versions"]] == [1, 2, 3]
    assert client.get("/timeline/nope/1").status_code == 404
