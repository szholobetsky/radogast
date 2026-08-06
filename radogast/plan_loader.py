"""Load a deepagent_md/deepagent_tree plan directory (index.md + item_*.md)
into the flat node list plan_analyzer needs.

Deliberately re-implements the tiny id-parsing convention (item_<dotted-id>.md,
title = first line stripped of '#') rather than importing it from 1bcoder --
radogast has no dependency on 1bcoder and this is a handful of lines, not
worth a cross-repo coupling for.
"""
from __future__ import annotations
import os
import re
from tqdm import tqdm

_ITEM_RE = re.compile(r'^item_([\d.]+)\.md$')


def _read_title_and_body(path: str) -> tuple[str, str]:
    with open(path, encoding="utf-8") as f:
        lines = f.read().splitlines()
    title = lines[0].lstrip("#").strip() if lines else ""
    body = "\n".join(lines[1:]).strip()
    return title, body


def load_plan(plan_dir: str) -> list[dict]:
    """Return an ordered list of {"id", "title", "content"} for every node in
    plan_dir, index.md included as id "0" (sorts first) so it participates in
    coverage/out-of-scope checks like any other node -- but excluded from
    similarity clustering by plan_analyzer, since it's the union of everything
    else by construction, not a sibling of anything.

    content is the file's own body (title line stripped) -- what actually
    gets embedded/scanned, matching what a human reviewing the node reads."""
    if not os.path.isdir(plan_dir):
        raise FileNotFoundError(f"not a plan directory: {plan_dir}")

    nodes: list[dict] = []

    index_path = os.path.join(plan_dir, "index.md")
    if os.path.isfile(index_path):
        title, body = _read_title_and_body(index_path)
        nodes.append({"id": "0", "title": title or "(index)", "content": body})

    ids: list[str] = []
    for fname in os.listdir(plan_dir):
        m = _ITEM_RE.match(fname)
        if m:
            ids.append(m.group(1))
    ids.sort(key=lambda x: tuple(int(p) for p in x.split(".")))

    for nid in tqdm(ids, desc="reading plan files", unit="file", leave=False):
        title, body = _read_title_and_body(os.path.join(plan_dir, f"item_{nid}.md"))
        nodes.append({"id": nid, "title": title or nid, "content": body})

    return nodes
