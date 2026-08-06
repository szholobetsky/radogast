"""Pairwise redundancy detection across a whole plan tree -- the cheap,
Sudoku-style "verify, don't regenerate" check: embed everything once,
compare via cosine similarity, cluster what's suspiciously close.

Separate from drift.py's goal-vs-conversation framing (a single angle
against one origin) -- this is N-vs-N, global across the plan, since
cross-branch redundancy (two different top-level branches independently
re-deriving the same sub-concept) is exactly as real a failure as
within-branch redundancy and a siblings-only comparison would miss it."""
from __future__ import annotations
import numpy as np
from tqdm import tqdm

from radogast.metrics.drift import embed


def embed_all(nodes: list[dict], model_name: str) -> np.ndarray | None:
    """Embed every node's content in one batch call. Returns None if
    embeddings are unavailable (mirrors drift.embed's own graceful
    degradation -- sentence-transformers is an optional [embed] extra).
    show_progress=True -- sentence_transformers.encode()'s own tqdm bar,
    the visible step users were staring at a silent hang for."""
    texts = [n.get("content", "") or n.get("title", "") for n in nodes]
    return embed(texts, model_name, show_progress=True)


def similarity_matrix(vecs: np.ndarray) -> np.ndarray:
    """N x N cosine similarity. Embeddings from drift.embed are already
    L2-normalized, so the dot product IS the cosine similarity -- no need
    to go through the degrees-angle framing drift.py uses for a single
    goal-vs-current comparison; plain [0, 1] similarity is the natural
    unit for a whole matrix."""
    return vecs @ vecs.T


def is_ancestor(a: str, b: str) -> bool:
    """True if node a is a dotted-id ancestor (or descendant) of node b, or
    vice versa -- e.g. "6.5" and "6.5.1". A child is EXPECTED to be similar
    to its own parent (that's CEILING/PART-OF working correctly, the child
    IS a piece of the parent) -- confirmed on real data (RRTrack plan4):
    "6.5" <-> "6.5.1" scored 0.956, right next to genuine sibling duplicates
    like "2.3.3" <-> "2.4" at 0.961, close enough that a threshold alone
    can't tell them apart. Ancestor/descendant pairs are excluded from
    redundancy detection entirely; only sibling-to-sibling and cross-branch
    similarity is a genuine smearing signal."""
    if a == b:
        return False
    shorter, longer = (a, b) if len(a) < len(b) else (b, a)
    return longer.startswith(shorter + ".")


def top_matches(ids: list[str], matrix: np.ndarray, exclude_self: bool = True) -> dict[str, tuple[str, float]]:
    """For each id, its single closest OTHER, NON-ANCESTOR node and the
    similarity score -- printed by default (no threshold) so a real cutoff
    can be read off actual data instead of guessed upfront.

    O(n^2) in pure Python (not vectorized -- ancestor exclusion makes a
    matrix-only argmax wrong), tqdm'd since a few hundred nodes is still a
    visible pause on the previous silent-hang complaint."""
    n = len(ids)
    result: dict[str, tuple[str, float]] = {}
    for i in tqdm(range(n), desc="nearest-neighbor scan", unit="node", leave=False):
        best_j, best_score = -1, -1.0
        for j in range(n):
            if exclude_self and i == j:
                continue
            if is_ancestor(ids[i], ids[j]):
                continue
            score = float(matrix[i, j])
            if score > best_score:
                best_j, best_score = j, score
        if best_j >= 0:
            result[ids[i]] = (ids[best_j], best_score)
    return result


def cluster_by_threshold(ids: list[str], matrix: np.ndarray, threshold: float) -> list[list[str]]:
    """Connected components over the "similarity >= threshold" adjacency
    graph, ancestor/descendant pairs excluded (see is_ancestor) -- plain
    union-find, no new dependency (numpy is already present, no need for
    scipy/sklearn for this). A cluster of size 1 means no duplicate found;
    only clusters of size >= 2 are redundancy candidates."""
    n = len(ids)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for i in tqdm(range(n), desc="duplicate clustering", unit="node", leave=False):
        for j in range(i + 1, n):
            if is_ancestor(ids[i], ids[j]):
                continue
            if float(matrix[i, j]) >= threshold:
                union(i, j)

    groups: dict[int, list[str]] = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(ids[i])
    return [members for members in groups.values() if len(members) >= 2]
