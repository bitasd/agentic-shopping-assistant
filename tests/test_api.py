import pytest
from fastapi.testclient import TestClient

from tests.conftest import needs_artifacts

pytestmark = needs_artifacts


@pytest.fixture(scope="module")
def client(monkeypatch_module):
    from api.main import app

    with TestClient(app) as c:  # context manager runs the lifespan (loads the assistant)
        yield c


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    mp.setenv("LLM_MODE", "fake")  # never hit the network from tests
    yield mp
    mp.undo()


def test_healthz(client):
    r = client.get("/healthz")
    assert r.status_code == 200 and r.json()["llm"] == "fake" and r.json()["artifacts"]


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200 and "Shopping Assistant" in r.text


def test_chat_creates_thread(client):
    r = client.post("/chat", json={"message": "compare yoga mats"}).json()
    assert r["thread_id"] and r["intent"] == "compare" and "|---" in r["response"]


def test_add_confirm_flow(client):
    r = client.post("/chat", json={"message": "add P0042", "thread_id": "api-1"}).json()
    assert r["pending_confirmation"]["proposal"][0]["id"] == "P0042"
    # while waiting for confirmation, new chat messages are rejected
    assert client.post("/chat", json={"message": "hi", "thread_id": "api-1"}).status_code == 409
    r = client.post("/confirm", json={"thread_id": "api-1", "approved": True}).json()
    assert r["cart"] == {"P0042": 1}


def test_confirm_without_pending_is_409(client):
    r = client.post("/confirm", json={"thread_id": "nope", "approved": True})
    assert r.status_code == 409


def test_validation(client):
    assert client.post("/chat", json={"message": ""}).status_code == 422
    assert client.post("/chat", json={"message": "x" * 1001}).status_code == 422
