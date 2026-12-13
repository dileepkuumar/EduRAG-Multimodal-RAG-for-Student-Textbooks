"""FastAPI endpoint tests with the mocked service (no credentials needed)."""

import pytest
from fastapi.testclient import TestClient

import main
from tests.conftest import make_service


@pytest.fixture
def client(settings):
    service = make_service(settings)
    main.app.dependency_overrides[main.get_service] = lambda: service
    with TestClient(main.app) as c:
        yield c
    main.app.dependency_overrides.clear()


def _upload(client, pdf_dir, name="synthetic_science.pdf"):
    with open(pdf_dir / name, "rb") as fh:
        return client.post("/books", files={"file": (name, fh, "application/pdf")},
                           data={"title": "Synthetic Science", "subject": "Science", "grade": "10"})


def test_upload_process_chat_and_artifacts(client, pdf_dir):
    resp = _upload(client, pdf_dir)
    assert resp.status_code == 200, resp.text
    book_id = resp.json()["book"]["book_id"]
    # TestClient runs background tasks before returning, so processing is done.
    book = client.get(f"/books/{book_id}").json()
    assert book["status"] == "ready" and book["title"] == "Synthetic Science"
    assert [b["book_id"] for b in client.get("/books").json()] == [book_id]

    # Duplicate upload is detected.
    again = _upload(client, pdf_dir).json()
    assert again["duplicate"] is True

    chat = client.post("/chat", json={"question": "What is Trevel?", "book_ids": [book_id]})
    assert chat.status_code == 200, chat.text
    body = chat.json()
    assert body["citations"] and body["disclosure"]
    url = body["visuals"][0]["artifact_url"]
    img = client.get(url)
    assert img.status_code == 200 and img.headers["content-type"] == "image/png"
    # No local filesystem paths leak in the response.
    assert str(client.app.dependency_overrides[main.get_service]().settings.data_dir) not in chat.text

    assert client.delete(f"/books/{book_id}").status_code == 200
    assert client.get(f"/books/{book_id}").status_code == 404


def test_rejects_non_pdf(client):
    resp = client.post("/books", files={"file": ("x.pdf", b"not a pdf", "application/pdf")})
    assert resp.status_code == 400 and "PDF" in resp.json()["detail"]


@pytest.mark.parametrize("path", [
    "/artifacts/0123456789abcdef/pages/..%2F..%2Fbooks.json",
    "/artifacts/0123456789abcdef/secret/p0001.jpg",
    "/artifacts/not-an-id/pages/p0001.jpg",
    "/artifacts/0123456789abcdef/pages/p0001.jpg",   # valid shape, does not exist
])
def test_artifact_access_is_restricted(client, path):
    assert client.get(path).status_code == 404


def test_chat_validation(client):
    assert client.post("/chat", json={"question": "", "book_ids": ["0123456789abcdef"]}).status_code == 422
    assert client.post("/chat", json={"question": "hi", "book_ids": ["../x"]}).status_code == 400
    resp = client.post("/chat", json={"question": "hi", "book_ids": ["0123456789abcdef"]})
    assert resp.json()["status"] == "no_books"


def test_health_hides_secrets(client, monkeypatch):
    monkeypatch.setenv("GOOGLE_API_KEY", "super-secret-value")
    body = client.get("/health").text
    assert "super-secret-value" not in body and '"credentials_configured":true' in body
