"""Incremental, in-process embedding index for a single deepagent_tree /
deepagent_tree_md / deepagent_md run -- the sequential (`_expand`, not
`_expand_bfs`) generation loop's context-keeper.

One instance per run: seeded once from whatever nodes already exist on disk
(resume/continue case), then grown by one vector per newly generated node.
Entirely in-process -- no subprocess, no MCP round-trip -- reuses
metrics.drift's module-level SentenceTransformer cache, so repeated
check()/add() calls across a long generation run only pay the embed cost,
not a model reload.

Sibling to plan_analyzer.py: same primitives (metrics.drift.embed,
metrics.similarity.is_ancestor, plan_loader.load_plan), incremental instead
of batch. Deliberately has no dependency on 1bcoder -- same rule
plan_loader.py already documents for itself."""
from __future__ import annotations
import numpy as np

from radogast.metrics.drift import embed
from radogast.metrics.similarity import is_ancestor


class LivePlanIndex:
    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5", threshold: float = 0.85):
        self.model_name = model_name
        self.threshold = threshold
        self.ids: list[str] = []
        self.vecs: np.ndarray | None = None

    def seed(self, plan_dir: str) -> None:
        """Embed whatever nodes already exist on disk -- the resume/continue
        case, where a previous run may have already written some item_*.md
        files before this process started. index.md (id "0") is excluded,
        same reasoning as plan_analyzer.analyze_plan: it's the union of
        everything else by construction, not a sibling of anything."""
        from radogast.plan_loader import load_plan
        try:
            nodes = load_plan(plan_dir)
        except FileNotFoundError:
            return
        nodes = [n for n in nodes if n["id"] != "0"]
        if not nodes:
            return
        vecs = embed([n["content"] or n["title"] for n in nodes], self.model_name,
                     show_progress=False)
        if vecs is not None:
            self.ids, self.vecs = [n["id"] for n in nodes], vecs

    def check(self, node_id: str, content: str) -> tuple[str, float] | None:
        """Read-only: embed content, compare against the current cache
        (ancestors of node_id excluded via is_ancestor), return the nearest
        non-ancestor match at/above threshold, or None. Does NOT add to the
        cache -- call add() separately once the final (possibly corrected)
        content is known, so a rejected draft never pollutes the index."""
        if self.vecs is None:
            return None
        vec = embed([content], self.model_name, show_progress=False)
        if vec is None:
            return None
        vec = vec[0]
        sims = self.vecs @ vec
        best_j, best_score = -1, -1.0
        for j, other_id in enumerate(self.ids):
            if is_ancestor(node_id, other_id):
                continue
            if sims[j] > best_score:
                best_j, best_score = j, float(sims[j])
        if best_j >= 0 and best_score >= self.threshold:
            return (self.ids[best_j], best_score)
        return None

    def add(self, node_id: str, content: str) -> None:
        """Append node_id/content's embedding to the cache."""
        vec = embed([content], self.model_name, show_progress=False)
        if vec is None:
            return
        vec = vec[0]
        self.ids.append(node_id)
        self.vecs = vec.reshape(1, -1) if self.vecs is None else np.vstack([self.vecs, vec])
