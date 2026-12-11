"""radogast's embedding choice: auto, sentence-transformers, Ollama. No network, no model."""
import sys

import numpy as np
import pytest

from radogast.metrics import drift


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    drift._auto.clear()
    monkeypatch.delenv("OLLAMA_HOST", raising=False)
    yield
    drift._auto.clear()


def fake_ollama(models, caps):
    calls = []

    def get(url, body=None, timeout=5):
        calls.append((url, body))
        if url.endswith("/api/tags"):
            return {"models": [{"name": m} for m in models]}
        if url.endswith("/api/show"):
            return {"capabilities": caps.get(body["model"], ["completion"])}
        if url.endswith("/api/embed"):
            return {"embeddings": [[float(len(t)), 1.0, 0.0] for t in body["input"]]}
        raise AssertionError(url)
    return get, calls


def test_auto_prefers_sentence_transformers(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", type(sys)("sentence_transformers"))
    assert drift.resolve_model("auto") == drift.ST_DEFAULT


def test_auto_without_st_takes_granite_first(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    get, _ = fake_ollama(["gemma3:1b", "nomic-embed-text:latest", "granite-embedding:30m"],
                         {"nomic-embed-text:latest": ["embedding"], "granite-embedding:30m": ["embedding"]})
    monkeypatch.setattr(drift, "_get", get)
    assert drift.resolve_model("auto") == "ollama://granite-embedding:30m"


def test_auto_without_st_takes_any_embedding_model(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    get, _ = fake_ollama(["gemma3:1b", "nomic-embed-text:latest"], {"nomic-embed-text:latest": ["embedding"]})
    monkeypatch.setattr(drift, "_get", get)
    assert drift.resolve_model("auto") == "ollama://nomic-embed-text:latest"


def test_auto_with_nothing_is_none(monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)
    def down(*a, **k):
        raise OSError("refused")
    monkeypatch.setattr(drift, "_get", down)
    assert drift.resolve_model("auto") is None
    assert drift.embed(["a"], "auto") is None
    assert drift.compute_drift(["x"], "goal", [], "auto")["available"] is False


def test_ollama_embed_batches_and_normalizes(monkeypatch):
    get, calls = fake_ollama([], {})
    monkeypatch.setattr(drift, "_get", get)
    v = drift.embed([f"t{i}" * (i + 1) for i in range(20)], "ollama://granite-embedding:30m@box:11434")
    assert v.shape == (20, 3)
    assert np.allclose(np.linalg.norm(v, axis=1), 1.0)
    embeds = [c for c in calls if c[0].endswith("/api/embed")]
    assert len(embeds) == 2 and embeds[0][0] == "http://box:11434/api/embed"
    assert embeds[0][1]["model"] == "granite-embedding:30m"


def test_host_order(monkeypatch):
    monkeypatch.setattr("radogast.config.load", lambda: {"ollama_host": ""})
    assert drift.ollama_host() == "http://127.0.0.1:11434"
    monkeypatch.setenv("OLLAMA_HOST", "panteon.local")
    assert drift.ollama_host() == "http://panteon.local:11434"
    monkeypatch.setattr("radogast.config.load", lambda: {"ollama_host": "10.0.0.5:11500"})
    assert drift.ollama_host() == "http://10.0.0.5:11500"
    assert drift.ollama_host("box") == "http://box:11434"


def test_a_named_model_is_kept():
    assert drift.resolve_model("BAAI/bge-small-en-v1.5") == "BAAI/bge-small-en-v1.5"
    assert drift.resolve_model("ollama://x") == "ollama://x"
