from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from app import main as main_module
from app import rag as rag_module
from app.config import DATA_DIR, settings
from app.rag import _rrf_fuse, load_index, tokenize
from build_index import parse_chunks

PORTFOLIO_PATH = DATA_DIR / "portfolio.md"


def test_portfolio_markdown_parses_into_semantic_chunks() -> None:
    chunks = parse_chunks(PORTFOLIO_PATH.read_text(encoding="utf-8"))
    ids = [chunk["id"] for chunk in chunks]

    assert len(chunks) >= 15
    assert len(ids) == len(set(ids))
    assert "profile-overview" in ids
    assert "experience-medco" in ids
    assert "project-dapurpresisi" in ids
    for chunk in chunks:
        assert chunk["title"]
        assert len(chunk["text"]) > 40
        assert chunk["text"].startswith("<!--") is False


def test_tokenize_keeps_technical_tokens() -> None:
    tokens = tokenize("Built C++ and FastAPI APIs at PT Medco E&P — IDR 58 Billion?")
    assert "c++" in tokens
    assert "fastapi" in tokens
    assert "medco" in tokens
    assert "idr" in tokens


def test_rrf_fuse_rewards_agreement() -> None:
    fused = _rrf_fuse(
        vector_ranking=[2, 0, 1, 3],
        keyword_ranking=[0, 1, 3, 2],
        k=60,
        limit=3,
    )
    assert [index for index, _ in fused] == [0, 2, 1]
    assert fused[0][1] > fused[1][1]


def test_embed_query_config_normalization_and_client_lifecycle(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[str, object] = {}

    class FakeModels:
        def embed_content(self, **kwargs: object) -> SimpleNamespace:
            captured.update(kwargs)
            return SimpleNamespace(
                embeddings=[SimpleNamespace(values=[3.0, 4.0])]
            )

    class FakeClient:
        def __init__(self) -> None:
            self.models = FakeModels()
            self.closed = False

        def close(self) -> None:
            self.closed = True

    fake_client = FakeClient()
    monkeypatch.setattr(rag_module, "_gemini_client", lambda: fake_client)

    vector = rag_module.embed_query("What did Azka build?")

    assert captured["model"] == settings.embedding_model
    config = captured["config"]
    assert config.task_type == "RETRIEVAL_QUERY"
    assert config.output_dimensionality == settings.embedding_dimensions
    assert fake_client.closed is True
    assert vector.tolist() == pytest.approx([0.6, 0.8])
    assert float((vector**2).sum()) == pytest.approx(1.0)


def test_retrieve_chunks_hybrid_fusion_returns_unique_top_k(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    bundle = load_index()
    target = next(
        index
        for index, chunk in enumerate(bundle.chunks)
        if chunk["id"] == "experience-medco"
    )
    monkeypatch.setattr(
        rag_module,
        "embed_query",
        lambda query: np.asarray(bundle.embeddings[target], dtype=np.float32),
    )

    results = rag_module.retrieve_chunks("PT Medco IDR 58 Billion", top_k=4)

    assert len(results) == 4
    assert len({result["id"] for result in results}) == 4
    assert results[0]["id"] == "experience-medco"
    # Each ranking contributes at most 1 / (rrf_k + 1); scores are rounded.
    assert all(0.0 < result["score"] <= 2.0 / 60 for result in results)


@pytest.fixture()
def client() -> TestClient:
    main_module._rate_buckets.clear()
    return TestClient(main_module.app)


def _headers(client_ip: str) -> dict[str, str]:
    return {"X-Forwarded-For": client_ip}


def test_health_reports_index(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["index_ready"] is True
    assert body["chunks"] == load_index().chunk_count


def test_cors_allows_localhost_and_blocks_unknown_origin(client: TestClient) -> None:
    allowed = client.options(
        "/api/chat",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert allowed.status_code == 200
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"

    blocked = client.options(
        "/api/chat",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert blocked.headers.get("access-control-allow-origin") is None


def test_chat_validation(client: TestClient) -> None:
    empty = client.post(
        "/api/chat", json={"messages": []}, headers=_headers("10.0.0.1")
    )
    assert empty.status_code == 422

    too_long = client.post(
        "/api/chat",
        json={"messages": [{"role": "user", "content": "x" * 1001}]},
        headers=_headers("10.0.0.2"),
    )
    assert too_long.status_code == 422

    last_assistant = client.post(
        "/api/chat",
        json={
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"},
            ]
        },
        headers=_headers("10.0.0.3"),
    )
    assert last_assistant.status_code == 422


def test_chat_rate_limit(client: TestClient) -> None:
    payload = {"messages": [{"role": "assistant", "content": "invalid last role"}]}
    for _ in range(settings.rate_limit_requests):
        response = client.post("/api/chat", json=payload, headers=_headers("10.1.1.1"))
        assert response.status_code == 422

    limited = client.post("/api/chat", json=payload, headers=_headers("10.1.1.1"))
    assert limited.status_code == 429


def test_chat_streams_mocked_groq(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        main_module,
        "settings",
        dataclasses.replace(settings, groq_api_key="test-key"),
    )
    monkeypatch.setattr(
        main_module,
        "retrieve_chunks",
        lambda query: [
            {
                "id": "experience-medco",
                "title": "Medco",
                "text": "Azka saved up to IDR 58 Billion annually.",
            }
        ],
    )

    captured: dict[str, object] = {}

    class FakeStream:
        def __init__(self) -> None:
            self._chunks = ["Azka ", "saved **IDR 58 Billion** ", "annually."]

        def __aiter__(self):
            async def generate():
                for text in self._chunks:
                    yield SimpleNamespace(
                        choices=[SimpleNamespace(delta=SimpleNamespace(content=text))]
                    )

            return generate()

    class FakeCompletions:
        async def create(self, **kwargs: object) -> FakeStream:
            captured.update(kwargs)
            return FakeStream()

    class FakeGroq:
        def __init__(self, api_key: str) -> None:
            self.api_key = api_key
            self.closed = False
            self.chat = SimpleNamespace(completions=FakeCompletions())

        async def close(self) -> None:
            self.closed = True
            captured["closed"] = True

    monkeypatch.setattr(main_module, "AsyncGroq", FakeGroq)

    response = client.post(
        "/api/chat",
        json={
            "messages": [
                {"role": "user", "content": "What did Azka do at Medco?"},
            ]
        },
        headers=_headers("10.2.2.2"),
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert response.text == "Azka saved **IDR 58 Billion** annually."
    assert captured["model"] == settings.groq_model
    assert captured["temperature"] == 0.4
    assert captured["reasoning_effort"] == "low"
    assert captured["stream"] is True
    assert captured["closed"] is True

    sent_messages = captured["messages"]
    assert isinstance(sent_messages, list)
    assert sent_messages[0]["role"] == "system"
    assert "IDR 58 Billion" in sent_messages[0]["content"]
    assert sent_messages[-1] == {
        "role": "user",
        "content": "What did Azka do at Medco?",
    }


def test_long_assistant_history_does_not_block_follow_up(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        main_module,
        "settings",
        dataclasses.replace(settings, groq_api_key="test-key"),
    )
    monkeypatch.setattr(main_module, "retrieve_chunks", lambda query: [])

    captured: dict[str, object] = {}

    class FakeStream:
        def __aiter__(self):
            async def generate():
                yield SimpleNamespace(
                    choices=[SimpleNamespace(delta=SimpleNamespace(content="Follow-up ok"))]
                )

            return generate()

    class FakeCompletions:
        async def create(self, **kwargs: object) -> FakeStream:
            captured.update(kwargs)
            return FakeStream()

    class FakeGroq:
        def __init__(self, api_key: str) -> None:
            self.chat = SimpleNamespace(completions=FakeCompletions())

        async def close(self) -> None:
            return None

    monkeypatch.setattr(main_module, "AsyncGroq", FakeGroq)

    long_reply = "Azka's detailed answer. " * 100
    assert len(long_reply) > settings.max_message_chars
    response = client.post(
        "/api/chat",
        json={
            "messages": [
                {"role": "user", "content": "Tell me about Azka's projects."},
                {"role": "assistant", "content": long_reply},
                {"role": "user", "content": "Which one uses FastAPI?"},
            ]
        },
        headers=_headers("10.3.3.3"),
    )

    assert response.status_code == 200
    assert response.text == "Follow-up ok"
    sent_messages = captured["messages"]
    assert isinstance(sent_messages, list)
    replayed = sent_messages[2]["content"]
    assert len(replayed) <= settings.max_message_chars
    assert replayed.startswith("Azka's detailed answer.")
