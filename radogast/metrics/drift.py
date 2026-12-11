"""Embedding-based drift angle between origin vector and current context window.

The embedding model (config "embedding_model", every command's --model):
  "auto"                       sentence-transformers when installed (radogast[embed]) -> bge-small as
                               before; else Ollama, when it answers and has an embedding model
                               (granite-embedding:30m first, else the first model whose capabilities
                               say "embedding"); else none: marker words only, as without [embed]
  "BAAI/bge-small-en-v1.5" ... a sentence-transformers model (needs radogast[embed])
  "ollama://name[@host:port]"  an Ollama embedding model; no torch needed
Ollama's address: the key's own @host, else config "ollama_host", else $OLLAMA_HOST, else this machine.
The drift thresholds (40 / 65 degrees) were set on bge-small: another model spreads its angles
differently.
"""
from __future__ import annotations
import json
import os
import sys
import urllib.request
import numpy as np

_model_cache: dict[str, object] = {}

ST_DEFAULT = "BAAI/bge-small-en-v1.5"
OLLAMA_PREFERRED = "granite-embedding:30m"
OLLAMA_DEFAULT_HOST = "http://127.0.0.1:11434"     # never "localhost": on Windows it tries ::1 first
OLLAMA_BATCH = 16
_auto: list = []                                   # the resolved "auto", once per process


def _norm_host(h: str) -> str:
    h = (h or "").strip().rstrip("/")
    if not h:
        return ""
    if not h.startswith(("http://", "https://")):
        h = "http://" + h
    if h.count(":") < 2:                           # no port
        h += ":11434"
    return h


def ollama_host(key_host: str = "") -> str:
    if key_host:
        return _norm_host(key_host)
    try:
        from radogast import config
        h = config.load().get("ollama_host") or ""
    except Exception:
        h = ""
    return _norm_host(h) or _norm_host(os.environ.get("OLLAMA_HOST", "")) or OLLAMA_DEFAULT_HOST


def _split_ollama(model_key: str) -> tuple[str, str]:
    rest = model_key[len("ollama://"):]
    name, _, host = rest.partition("@")
    return name, ollama_host(host)


def _get(url: str, body: dict | None = None, timeout: float = 5):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def ollama_embedding_models(host: str) -> list[str]:
    """The models at `host` whose capabilities say "embedding" ([] when Ollama does not answer)."""
    try:
        names = [m["name"] for m in _get(host + "/api/tags", timeout=3).get("models", [])]
    except Exception:
        return []
    out = []
    for n in names:
        try:
            if "embedding" in (_get(host + "/api/show", {"model": n}, timeout=5).get("capabilities") or []):
                out.append(n)
        except Exception:
            pass
    return out


def resolve_model(model_name: str) -> str | None:
    """"auto" -> the model this computer can run (see the module's docstring); others as given."""
    if (model_name or "auto") != "auto":
        return model_name
    if not _auto:
        try:
            import sentence_transformers  # noqa: F401
            _auto.append(ST_DEFAULT)
        except ImportError:
            host = ollama_host()
            found = ollama_embedding_models(host)
            pick = next((m for m in found if m.split(":latest")[0] == OLLAMA_PREFERRED), None) \
                or (found[0] if found else None)
            _auto.append(f"ollama://{pick}" if pick else None)
            if pick:
                print(f"  [radogast] embeddings: {pick} at {host} (Ollama)", file=sys.stderr, flush=True)
    return _auto[0]


def _ollama_embed(texts: list[str], model_key: str) -> np.ndarray | None:
    name, host = _split_ollama(model_key)
    vecs = []
    try:
        for i in range(0, len(texts), OLLAMA_BATCH):
            r = _get(host + "/api/embed", {"model": name, "input": texts[i:i + OLLAMA_BATCH]}, timeout=300)
            vecs.extend(r["embeddings"])
    except Exception as e:
        print(f"  [radogast] Ollama embeddings unavailable ({name} at {host}): {e}", file=sys.stderr, flush=True)
        return None
    v = np.asarray(vecs, dtype=np.float32)
    n = np.linalg.norm(v, axis=1, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


def _get_model(model_name: str):
    if model_name not in _model_cache:
        try:
            import os
            import sys
            # sentence_transformers/huggingface_hub otherwise contacts the
            # HF Hub on EVERY load just to check for a newer revision, even
            # when the weights are already fully cached locally --
            # confirmed live: "Loading weights" itself completes near-
            # instantly from cache, the delay/"sending unauthenticated
            # requests to the HF Hub" warning is purely that metadata
            # round-trip, not a re-download. HF_HUB_OFFLINE=1 skips it
            # entirely when cached; only set if the caller hasn't already
            # picked a value. MUST happen before `import sentence_transformers`
            # (transitively imports huggingface_hub) -- confirmed live that
            # setting it afterward is too late, huggingface_hub reads/caches
            # this at import time, not per-call.
            had_env = "HF_HUB_OFFLINE" in os.environ
            if not had_env:
                os.environ["HF_HUB_OFFLINE"] = "1"
            try:
                from sentence_transformers import SentenceTransformer
                print(f"  [radogast] loading model {model_name}...", file=sys.stderr, flush=True)
                _model_cache[model_name] = SentenceTransformer(model_name)
            except Exception:
                # Not cached locally yet (first-ever use of this model on
                # this machine, or the forced-offline import path failed
                # outright) -- fall back to a real, network-allowed load so
                # it downloads and caches normally. Re-imports with a fresh
                # sys.modules entry aren't needed: huggingface_hub reads the
                # env var at call time inside its own request functions too,
                # not only at its own module import.
                if not had_env:
                    del os.environ["HF_HUB_OFFLINE"]
                from sentence_transformers import SentenceTransformer
                print(f"  [radogast] loading model {model_name}...", file=sys.stderr, flush=True)
                _model_cache[model_name] = SentenceTransformer(model_name)
            print(f"  [radogast] model ready.", file=sys.stderr, flush=True)
        except ImportError:
            return None
    return _model_cache[model_name]


def embed(texts: list[str], model_name: str, show_progress: bool = False) -> np.ndarray | None:
    """show_progress defaults False -- the conversation-drift callers here
    (compute_drift/compute_trajectory) embed 2-a-handful of texts at a time,
    where a progress bar is just flicker. Plan-mode (similarity.embed_all)
    passes True explicitly -- hundreds of texts, and the model's own
    sentence_transformers.encode() progress bar (tqdm-based) is the natural,
    already-built place to show it, not a hand-rolled wrapper loop."""
    model_name = resolve_model(model_name)
    if model_name is None:
        return None
    if model_name.startswith("ollama://"):
        return _ollama_embed(list(texts), model_name)
    model = _get_model(model_name)
    if model is None:
        return None
    return model.encode(texts, normalize_embeddings=True, show_progress_bar=show_progress)


def cosine_angle(v1: np.ndarray, v2: np.ndarray) -> float:
    cos = float(np.dot(v1, v2))  # pre-normalized → dot = cosine
    return float(np.degrees(np.arccos(np.clip(cos, -1.0, 1.0))))


def compute_drift(
    messages: list[str],
    goal: str,
    key_terms: list[str],
    model_name: str,
    max_window: int = 5,
) -> dict:
    """
    Returns drift_angle (degrees) and status, or None values if embeddings unavailable.
    """
    origin_text = goal + " " + " ".join(key_terms)
    current_text = " ".join(messages[-max_window:])

    vecs = embed([origin_text, current_text], model_name)
    if vecs is None:
        return {"angle": None, "status": "no_embeddings", "available": False}

    angle = cosine_angle(vecs[0], vecs[1])
    if angle <= 40.0:
        status = "on_track"
    elif angle <= 65.0:
        status = "warning"
    else:
        status = "critical"

    return {"angle": round(angle, 1), "status": status, "available": True}


def compute_trajectory(
    messages: list[str],
    goal: str,
    key_terms: list[str],
    model_name: str,
) -> list[float] | None:
    """Drift angle at each message turn (for timeline visualization)."""
    origin_text = goal + " " + " ".join(key_terms)
    texts = [origin_text] + [" ".join(messages[: i + 1]) for i in range(len(messages))]
    vecs = embed(texts, model_name)
    if vecs is None:
        return None
    origin_vec = vecs[0]
    return [round(cosine_angle(origin_vec, vecs[i + 1]), 1) for i in range(len(messages))]
