"""Orchestrates plan-tree analysis: load nodes, embed, cluster duplicates,
per-node coverage/out-of-scope -- the deepagent_md/deepagent_tree counterpart
to analyzer.py's conversation-oriented analyze(). Deliberately does not reuse
metrics/markers.py or metrics/trends.py: both are sequence-over-time concepts
(FSM stage voting, sparklines over message segments) that have no meaning for
a static tree with no temporal order."""
from __future__ import annotations
from dataclasses import dataclass, field
from tqdm import tqdm

from radogast.target import Target
from radogast.plan_loader import load_plan
from radogast.metrics import coverage, balance
from radogast.metrics import similarity


@dataclass
class PlanNodeResult:
    id: str
    title: str
    coverage_ratio: float
    cumulative_coverage: float              # running union of "defined" terms up to and including this node, in tree order -- see analyze_plan
    term_coverage: dict[str, str]
    out_of_scope_hits: dict[str, int]
    nearest: tuple[str, float] | None       # (other node id, similarity) or None
    cluster_id: int | None                  # index into report.clusters, or None


@dataclass
class TermAppearance:
    term: str
    rank: int | None        # 1-based order of first appearance across the tree, None if never found
    first_id: str | None    # node id where the term first appears (mentioned OR defined -- see
                             # analyze_plan; this is a looser bar than cumulative_coverage's
                             # "defined" requirement, deliberately -- it answers "where does this
                             # word first show up at all", not "where was it properly established")


@dataclass
class PlanReport:
    plan_dir: str
    nodes: list[PlanNodeResult] = field(default_factory=list)
    clusters: list[list[str]] = field(default_factory=list)   # each: list of node ids
    term_appearances: list[TermAppearance] = field(default_factory=list)
    embeddings_available: bool = True
    mean_coverage: float = 0.0
    final_cumulative_coverage: float = 0.0  # cumulative_coverage of the LAST node -- "how much of
                                             # the vocabulary got formally defined ANYWHERE in the
                                             # whole tree" -- a more honest single readiness number
                                             # than mean_coverage, which just averages per-node scores
                                             # that are individually low by design (see cli.py's cov
                                             # explanation: no single section is expected to define
                                             # every term, the whole tree together is)
    total_out_of_scope_hits: int = 0


def _out_of_scope_hits(text: str, terms: list[str]) -> dict[str, int]:
    import re
    hits = {}
    for term in terms:
        n = len(re.findall(re.escape(term), text, re.IGNORECASE))
        if n > 0:
            hits[term] = n
    return hits


def analyze_plan(plan_dir: str, target: Target, cfg: dict,
                 threshold: float = 0.85) -> PlanReport:
    nodes = load_plan(plan_dir)
    if not nodes:
        return PlanReport(plan_dir=plan_dir, embeddings_available=False)

    embed_model = cfg.get("embedding_model", "BAAI/bge-small-en-v1.5")
    vecs = similarity.embed_all(nodes, embed_model)
    embeddings_available = vecs is not None

    ids = [n["id"] for n in nodes]
    nearest_map: dict[str, tuple[str, float]] = {}
    clusters: list[list[str]] = []
    cluster_of: dict[str, int] = {}

    if embeddings_available:
        # index.md (id "0") is the union of everything else by construction --
        # comparing it against its own children would flag every node as
        # "similar to the whole", not a genuine sibling duplicate. Excluded
        # from clustering/nearest-neighbor, still gets coverage/out-of-scope
        # checked below like any other node.
        cluster_ids = [i for i in ids if i != "0"]
        cluster_idx = [ids.index(i) for i in cluster_ids]
        sub_vecs = vecs[cluster_idx]
        matrix = similarity.similarity_matrix(sub_vecs)

        nearest_map = similarity.top_matches(cluster_ids, matrix)
        clusters = similarity.cluster_by_threshold(cluster_ids, matrix, threshold)
        for cidx, members in enumerate(clusters):
            for m in members:
                cluster_of[m] = cidx

    results: list[PlanNodeResult] = []
    total_cov = 0.0
    total_oos = 0
    n_terms = len(target.key_terms)
    # Running UNION of terms seen "defined" so far, walked in the same
    # dot-notation tree order load_plan already sorts nodes into (index.md
    # first, then item ids depth-first-ish by numeric id). A term counts
    # toward cumulative coverage exactly once, the first time any node
    # defines it -- a term re-defined in three later sections doesn't add
    # 3x to the running total, it was already covered. No single section is
    # expected to define every key_term (that's what makes per-node cov=20%
    # on a 5-way-even split "perfect", not a defect) -- cumulative_coverage
    # is the metric that should approach 100% by the last node instead.
    covered_terms: set[str] = set()
    # First node id (in the same tree-walk order) where each term appears at
    # all -- mentioned OR defined, deliberately looser than covered_terms
    # above (which only counts "defined"). Answers a different question:
    # not "was this term properly established" but "where does it first
    # show up, in reading order" -- a term that's absent everywhere gets no
    # entry here at all.
    first_seen: dict[str, str] = {}
    for n in tqdm(nodes, desc="coverage / out-of-scope scan", unit="node", leave=False):
        text = n["content"]
        cov = coverage.term_coverage(text, target.key_terms)
        ratio = coverage.coverage_ratio(cov)
        oos = _out_of_scope_hits(text, target.out_of_scope)
        total_cov += ratio
        total_oos += sum(oos.values())

        for term, status in cov.items():
            if status == "defined":
                covered_terms.add(term)
            if status != "absent" and term not in first_seen:
                first_seen[term] = n["id"]
        cum_ratio = round(len(covered_terms) / n_terms, 3) if n_terms else 0.0

        results.append(PlanNodeResult(
            id=n["id"], title=n["title"],
            coverage_ratio=ratio, cumulative_coverage=cum_ratio,
            term_coverage=cov, out_of_scope_hits=oos,
            nearest=nearest_map.get(n["id"]),
            cluster_id=cluster_of.get(n["id"]),
        ))

    # Rank found terms by WHERE they first appeared, in tree-walk order (not
    # alphabetically, not by their order in target.key_terms) -- matches
    # what a human reading the tree top to bottom would encounter first.
    # Terms never found at all get rank=None, listed after the found ones,
    # in their original key_terms order (there's no "appearance order" for
    # something that never appeared).
    id_order = {n["id"]: idx for idx, n in enumerate(nodes)}
    found_terms = sorted(first_seen.keys(), key=lambda t: id_order.get(first_seen[t], len(nodes)))
    not_found_terms = [t for t in target.key_terms if t not in first_seen]
    term_appearances = [
        TermAppearance(term=t, rank=i + 1, first_id=first_seen[t])
        for i, t in enumerate(found_terms)
    ] + [
        TermAppearance(term=t, rank=None, first_id=None)
        for t in not_found_terms
    ]

    return PlanReport(
        plan_dir=plan_dir,
        nodes=results,
        clusters=clusters,
        term_appearances=term_appearances,
        embeddings_available=embeddings_available,
        mean_coverage=round(total_cov / len(results), 3) if results else 0.0,
        final_cumulative_coverage=results[-1].cumulative_coverage if results else 0.0,
        total_out_of_scope_hits=total_oos,
    )
