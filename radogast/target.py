"""Target schema: load from YAML, auto-derive from plain text prompt."""
from __future__ import annotations
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import numpy as np
import yaml


# ── data model ────────────────────────────────────────────────────────────────

@dataclass
class Milestone:
    name: str
    markers: list[str] = field(default_factory=list)
    evidence: str = ""


@dataclass
class Verification:
    mandatory_terms: list[str] = field(default_factory=list)


@dataclass
class Target:
    goal: str
    key_terms: list[str] = field(default_factory=list)
    milestones: list[Milestone] = field(default_factory=list)
    marker_words: dict[str, list[str]] = field(default_factory=dict)
    verification: Verification = field(default_factory=Verification)
    out_of_scope: list[str] = field(default_factory=list)


# ── loader ────────────────────────────────────────────────────────────────────

def load_target(path: str) -> Target:
    with open(path, encoding="utf-8") as f:
        try:
            data: dict = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(
                f"Invalid YAML in {path}: {e}\n"
                "Tip: wrap values containing backticks or special chars in quotes."
            ) from e

    milestones = [
        Milestone(
            name=m["name"],
            markers=m.get("markers", []),
            evidence=m.get("evidence", ""),
        )
        for m in data.get("milestones", [])
    ]

    raw_f = data.get("verification", [])
    if isinstance(raw_f, list):
        mandatory_terms = raw_f
    else:
        mandatory_terms = raw_f.get("mandatory_terms", [])
    verification = Verification(mandatory_terms=mandatory_terms)

    return Target(
        goal=data.get("goal", ""),
        key_terms=data.get("key_terms", []),
        milestones=milestones,
        marker_words=data.get("marker_words", {}),
        verification=verification,
        out_of_scope=data.get("out_of_scope", []),
    )


# ── auto-derive from prompt text (no LLM) ────────────────────────────────────

_STOPWORDS = {
    "a", "an", "the", "and", "or", "for", "to", "of", "in", "on", "at",
    "by", "with", "from", "that", "this", "is", "are", "be", "as", "it",
    "its", "i", "we", "you", "me", "my", "our", "your", "will", "can",
    "do", "does", "create", "build", "make", "develop", "write", "design",
    "implement", "generate", "produce", "about", "into", "via", "using",
    # Ukrainian
    "та", "і", "або", "що", "як", "це", "для", "до", "на", "по",
    "з", "зі", "із", "у", "в", "при", "про", "щоб", "але",
}

_INTENT_VERBS = [
    "write", "create", "build", "develop", "implement", "design",
    "analyze", "explain", "compare", "refactor", "fix", "debug",
    "написати", "створити", "побудувати", "розробити", "реалізувати",
    "пояснити", "порівняти", "виправити", "проаналізувати",
]


def derive_target(prompt_text: str) -> Target:
    """Extract a minimal Target from any prompt text without LLM."""
    text = prompt_text.strip()

    # intent verb (first match wins)
    intent = next((v for v in _INTENT_VERBS if re.search(rf'\b{v}\b', text, re.IGNORECASE)), "")

    # extract candidate nouns: capitalized words, technical terms, quoted phrases
    quoted = re.findall(r'"([^"]+)"|\'([^\']+)\'', text)
    quoted_terms = [q[0] or q[1] for q in quoted]

    words = re.findall(r'\b[A-Za-zА-Яа-яІіЇїЄєҐґ][A-Za-zА-Яа-яІіЇїЄєҐґ\-]{2,}\b', text)
    key_terms = list(dict.fromkeys(
        [w for w in words if w.lower() not in _STOPWORDS and w.lower() not in _INTENT_VERBS]
        + quoted_terms
    ))[:12]

    goal = text.split("\n")[0][:120]

    verification = Verification(mandatory_terms=key_terms[:3])

    return Target(
        goal=goal,
        key_terms=key_terms,
        verification=verification,
    )


_SENTENCE_RE = re.compile(r'(?<=[.!?])\s+')


def _chunk_text(text: str, max_words: int = 400) -> list[str]:
    words = text.split()
    chunks = [" ".join(words[i:i + max_words]) for i in range(0, len(words), max_words)]
    return chunks or [text]


def _document_vector(text: str, model_name: str):
    """Mean-pooled, re-normalized embedding across ~400-word chunks of
    `text`, not one embed() call on the whole string. A single call
    silently truncates at the model's own max sequence length (e.g. ~512
    tokens for BAAI/bge-small-en-v1.5, roughly 350-400 English words),
    which would bias the "what is this document about" centroid toward
    whatever happens to be first -- exactly wrong for a whole plan tree
    (index.md + every item_<id>.md), where a term several levels deep is
    just as real a project term as anything in the overview. Chunking +
    averaging lets content from anywhere in a long document contribute.
    Returns None if embeddings are unavailable (same graceful-degradation
    contract as embed() itself)."""
    from radogast.metrics.drift import embed

    vecs = embed(_chunk_text(text), model_name)
    if vecs is None:
        return None
    mean = vecs.mean(axis=0)
    norm = float(np.linalg.norm(mean))
    return mean / norm if norm > 0 else mean


def _pick_goal_sentence(text: str, doc_vec, model_name: str, fallback: str) -> str:
    """The sentence whose OWN embedding is closest to the whole
    document's centroid -- same embedding-centrality principle as
    derive_target_embedded's key_terms, applied at sentence granularity
    instead of word granularity, so `goal` reads as an actual sentence
    about the project instead of derive_target()'s "first 120 raw
    characters" (which is generic instructional preamble, not project
    content, for a composed meta-prompt)."""
    from radogast.metrics.drift import embed

    sentences = [s.strip() for s in _SENTENCE_RE.split(text) if len(s.strip()) >= 20]
    if not sentences or doc_vec is None:
        return fallback
    sentences = sentences[:60]  # plenty for a representative pick, keeps this fast
    vecs = embed(sentences, model_name)
    if vecs is None:
        return fallback
    scores = vecs @ doc_vec
    best_idx = int(scores.argmax())
    return sentences[best_idx][:200]


def derive_target_embedded(text: str, model_name: str = "BAAI/bge-small-en-v1.5",
                           top_n: int = 12, reference_text: str | None = None) -> Target | None:
    """Embedding-centrality keyword extraction: candidates are every
    unique non-stopword word in `text` (same word regex derive_target()
    uses), ranked by cosine similarity to a centroid embedding -- instead
    of derive_target()'s own "first N unique words in raw document order".

    Confirmed empirically this matters, not just theoretically:
    derive_target() silently produces zero useful key_terms when `text`
    is a composed meta-prompt (e.g. "You are an expert software architect
    ... decompose the project requirement: <the real task>..."), because
    every one of its 12 slots fills up with generic instructional
    vocabulary before the scan ever reaches the real task's own words,
    which come later in the string. Embedding centrality doesn't care
    about position -- domain-specific nouns (project/tech names) tend to
    score higher against the whole-document embedding than generic
    instructional filler regardless of where they sit in the text.

    `reference_text`, if given, is what the centroid is computed FROM
    instead of `text` itself -- `text` still supplies every CANDIDATE
    word, only the ranking target changes. Also confirmed empirically
    necessary: `text` = a whole deepagent_md plan tree (index.md + every
    item_<id>.md) is dominated, by sheer volume, by generic
    implementation/architecture vocabulary ("protocols", "concurrency",
    "scalability", "endpoints") -- that IS what most of a deeply
    decomposed technical tree talks about at every level, regardless of
    the project's actual domain. Domain-specific words (a project name,
    "Kotlin", "PostgreSQL") are real but comparatively rare, localized to
    a handful of nodes, so they lose to generic architecture-speak on
    "how close is this word to the whole tree's own average meaning".
    Passing the plan's own short root-task text (e.g. index.md alone) as
    `reference_text` fixes this: candidates are still drawn from the
    WHOLE tree (so a term several levels deep can still be found), but
    ranked by relevance to what the project is actually ABOUT, not by
    centrality within a document that mostly discusses HOW to build it.
    Falls back to `text` itself when `reference_text` is empty/None, same
    as the very first version of this function (single-text centrality).

    A light same-first-5-characters dedup skips near-duplicate stem
    variants (decompose/decomposition/decomposed/recursive/recursively
    are all "the same word" for this purpose) so the fixed top_n budget
    isn't spent on several spellings of one concept.

    Returns None (not a raised error) if sentence-transformers/the model
    aren't available -- same graceful-degradation contract as
    metrics.similarity.embed_all -- so callers fall back to plain
    derive_target() instead of failing outright."""
    from radogast.metrics.drift import embed

    words = re.findall(r'\b[A-Za-zА-Яа-яІіЇїЄєҐґ][A-Za-zА-Яа-яІіЇїЄєҐґ\-]{2,}\b', text)
    seen_lower: set[str] = set()
    candidates: list[str] = []
    for w in words:
        lw = w.lower()
        if lw in _STOPWORDS or lw in _INTENT_VERBS or lw in seen_lower:
            continue
        seen_lower.add(lw)
        candidates.append(w)
        if len(candidates) >= 500:  # safety cap for a very large plan tree
            break
    if not candidates:
        return None

    doc_vec = _document_vector(reference_text.strip() if reference_text and reference_text.strip() else text, model_name)
    if doc_vec is None:
        return None
    cand_vecs = embed(candidates, model_name)
    if cand_vecs is None:
        return None
    scores = cand_vecs @ doc_vec

    ranked = sorted(zip(candidates, scores), key=lambda item: -item[1])
    key_terms: list[str] = []
    used_prefixes: set[str] = set()
    for term, _score in ranked:
        prefix = term.lower()[:5]
        if prefix in used_prefixes:
            continue
        used_prefixes.add(prefix)
        key_terms.append(term)
        if len(key_terms) >= top_n:
            break

    goal = _pick_goal_sentence(text, doc_vec, model_name, fallback=text.split("\n")[0][:120])
    return Target(goal=goal, key_terms=key_terms, verification=Verification(mandatory_terms=key_terms[:3]))


def target_to_yaml(target: Target) -> str:
    data: dict[str, Any] = {"goal": target.goal}
    if target.key_terms:
        data["key_terms"] = target.key_terms
    if target.milestones:
        data["milestones"] = [
            {"name": m.name, "markers": m.markers, "evidence": m.evidence}
            for m in target.milestones
        ]
    if target.marker_words:
        data["marker_words"] = target.marker_words
    if target.verification.mandatory_terms:
        data["verification"] = target.verification.mandatory_terms
    if target.out_of_scope:
        data["out_of_scope"] = target.out_of_scope
    return yaml.dump(data, allow_unicode=True, sort_keys=False)


# ── message loaders ───────────────────────────────────────────────────────────

def load_messages(source: str) -> list[dict]:
    """Load messages from JSON file or stdin (-). Returns list of {role, content} dicts."""
    if source == "-":
        import sys
        raw = sys.stdin.read()
    else:
        raw = Path(source).read_text(encoding="utf-8")

    try:
        data = json.loads(raw)
        if isinstance(data, list):
            return data
        if isinstance(data, dict) and "messages" in data:
            return data["messages"]
    except json.JSONDecodeError:
        pass

    # yasna indexed format:
    #   :::agent: claude
    #   :::date: 2026-05-19
    #   ---
    #   [user] text...   OR   === user ===\ntext...  (1bcoder ctx format)
    if raw.startswith(":::") or "\n---\n" in raw:
        body = raw.split("\n---\n", 1)[-1]
        messages = []
        role = "user"
        buf: list[str] = []
        for line in body.splitlines():
            # [user] / [assistant] — yasna claude/aider/... format
            m = re.match(r'^\[(user|assistant|human|model)\]\s*(.*)', line, re.IGNORECASE)
            if m:
                if buf:
                    messages.append({"role": role, "content": "\n".join(buf).strip()})
                    buf = []
                raw_role = m.group(1).lower()
                role = "assistant" if raw_role in ("assistant", "model") else "user"
                if m.group(2):
                    buf.append(m.group(2))
                continue
            # === user === / === assistant === — 1bcoder ctx format
            m2 = re.match(r'^===\s*(user|assistant|system)\s*===\s*$', line, re.IGNORECASE)
            if m2:
                if buf:
                    messages.append({"role": role, "content": "\n".join(buf).strip()})
                    buf = []
                role = "assistant" if m2.group(1).lower() == "assistant" else "user"
                continue
            buf.append(line)
        if buf:
            messages.append({"role": role, "content": "\n".join(buf).strip()})
        return [m for m in messages if m["content"].strip()]

    # 1bcoder ctx format without yasna wrapper (raw ctx file passed directly)
    if "=== user ===" in raw or "=== assistant ===" in raw:
        messages = []
        role = "user"
        buf: list[str] = []
        for line in raw.splitlines():
            m = re.match(r'^===\s*(user|assistant|system)\s*===\s*$', line, re.IGNORECASE)
            if m:
                if buf:
                    messages.append({"role": role, "content": "\n".join(buf).strip()})
                    buf = []
                role = "assistant" if m.group(1).lower() == "assistant" else "user"
            else:
                buf.append(line)
        if buf:
            messages.append({"role": role, "content": "\n".join(buf).strip()})
        return [m for m in messages if m["content"].strip()]

    # fallback: markdown "**User:**" / "**Assistant:**"
    messages = []
    role = "user"
    buf = []
    for line in raw.splitlines():
        m = re.match(r'\*\*(User|Assistant|Human|AI)\*\*:?\s*(.*)', line, re.IGNORECASE)
        if m:
            if buf:
                messages.append({"role": role, "content": "\n".join(buf).strip()})
                buf = []
            role = "user" if m.group(1).lower() in ("user", "human") else "assistant"
            if m.group(2):
                buf.append(m.group(2))
        else:
            buf.append(line)
    if buf:
        messages.append({"role": role, "content": "\n".join(buf).strip()})
    return messages
