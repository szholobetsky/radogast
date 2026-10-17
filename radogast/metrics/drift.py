"""Embedding-based drift angle between origin vector and current context window."""
from __future__ import annotations
import numpy as np

_model_cache: dict[str, object] = {}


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
