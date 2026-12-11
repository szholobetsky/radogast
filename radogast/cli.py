"""CLI entry point: radogast init | analyze | watch | target derive | target validate | plan init | plan analyze"""
from __future__ import annotations
import json
import sys
import time
from pathlib import Path

import click
import yaml

from radogast import config as _cfg
from radogast.target import load_target, derive_target, derive_target_embedded, target_to_yaml, load_messages
from radogast.analyzer import analyze, RadogastReport
from radogast.plan_analyzer import analyze_plan, PlanReport

# ── encoding-safe output ──────────────────────────────────────────────────────
import sys as _sys
_UTF8 = (getattr(_sys.stdout, "encoding", "") or "").lower().replace("-", "") in ("utf8", "utf-8")

def _u(utf_str: str, ascii_str: str) -> str:
    return utf_str if _UTF8 else ascii_str

_SEP   = _u("─", "-")
_TICK  = _u("✓", "+")
_CROSS = _u("✗", "x")
_WAVE  = "~"
_FULL  = _u("█", "#")
_EMPTY = _u("░", ".")
_ARR   = _u("→", "->")

# ── colour helpers ────────────────────────────────────────────────────────────
_R = "\033[0m"
_RED = "\033[91m"
_YEL = "\033[93m"
_GRN = "\033[92m"
_CYA = "\033[96m"
_DIM = "\033[2m"

_STATUS_COLOR = {
    "on_track": _GRN,
    "warning": _YEL,
    "critical": _RED,
    "no_embeddings": _DIM,
    "disabled": _DIM,
}
_COV_COLOR = {"defined": _GRN, "mentioned": _YEL, "absent": _RED}


def _bar(value: float, width: int = 12) -> str:
    filled = int(round(value * width))
    return _FULL * filled + _EMPTY * (width - filled)


def _print_summary(report: RadogastReport, milestones: list) -> None:
    """Print a compact machine-readable summary line for gate/script consumption."""
    parts = ["SUMMARY"]

    if report.drift_angle is not None:
        drift_pct = int(min(report.drift_angle / 40.0 * 100, 100))
        parts.append(f"Drift:{drift_pct}%")
    else:
        parts.append("Drift:N/A")

    for ms in milestones:
        short = ms.name[:15].replace(" ", "_")
        if ms.name == report.active_milestone:
            parts.append(f"{short}:Complete")
        else:
            mt = report.milestone_trends.get(ms.name, {})
            markers = mt.get("markers", {})
            if markers:
                seen = sum(1 for mtr in markers.values() if mtr.get("trend", "absent") != "absent")
                pct = int(seen / len(markers) * 100)
                parts.append(f"{short}:{pct}%")
            elif report.milestone_votes.get(ms.name, 0) > 0:
                parts.append(f"{short}:Complete")
            else:
                parts.append(f"{short}:0%")

    total_pct = int(report.coverage_ratio * 100)
    # POSITIVE/NEGATIVE verdict: all milestones complete + no verification failures
    all_hit = (report.active_milestone == milestones[-1].name if milestones else True)
    verdict = "POSITIVE" if (all_hit and not report.verification_fails) else "NEGATIVE"
    parts.append(f"Total:{total_pct}%")
    parts.append(verdict)
    click.echo(" ".join(parts))


def _print_report(report: RadogastReport, target, fmt: str):
    if fmt == "json":
        out = {
            "drift_angle": report.drift_angle,
            "drift_status": report.drift_status,
            "active_milestone": report.active_milestone,
            "term_coverage": report.term_coverage,
            "coverage_ratio": report.coverage_ratio,
            "rouge1": report.rouge1,
            "balance": report.balance,
            "glossary": {k: v for k, v in report.glossary.items() if v},
            "verification_fails": report.verification_fails,
            "oos_hits": report.oos_hits,
            "oos_recent": report.oos_recent,
            "suggestions": report.suggestions,
        }
        click.echo(json.dumps(out, ensure_ascii=False, indent=2))
        return

    target_goal = target.goal if hasattr(target, "goal") else str(target)
    target_milestones = target.milestones if hasattr(target, "milestones") else []

    # text output
    click.echo(f"\n{_CYA}[radogast]{_R} target: {target_goal[:80]}")
    click.echo(_SEP * 60)

    # drift
    ds = report.drift_status
    dc = _STATUS_COLOR.get(ds, "")
    if report.drift_angle is not None:
        click.echo(f"DRIFT:    {dc}{report.drift_angle:5.1f}deg  {ds}{_R}")
    else:
        click.echo(f"DRIFT:    {_YEL}not available{_R}  {_DIM}{_ARR}  pip install \"radogast[embed]\", or an Ollama embedding model (ollama pull granite-embedding:30m){_R}")

    # milestone
    if report.active_milestone:
        click.echo(f"STAGE:    {_CYA}{report.active_milestone}{_R}  "
                   f"{_DIM}votes={report.milestone_votes}{_R}")
    else:
        click.echo(f"STAGE:    {_DIM}no milestone detected{_R}")

    # coverage
    click.echo(f"\nTERM COVERAGE  ({len([v for v in report.term_coverage.values() if v=='defined'])}"
               f"/{len(report.term_coverage)} defined)  ROUGE-1={report.rouge1:.2f}")
    _TREND_ARROW = {"growing": _u("↑", "^"), "declining": _u("↓", "v"), "stable": _u("→", "-"),
                    "peak_early": _u("↘", "\\"), "peak_late": _u("↗", "/"), "absent": " "}
    for term, status in report.term_coverage.items():
        c = _COV_COLOR.get(status, "")
        tr = report.term_trends.get(term, {})
        spark = tr.get("spark", "·····")
        trend = tr.get("trend", "")
        arrow = _TREND_ARROW.get(trend, " ")
        tc = _GRN if trend == "growing" else _RED if trend in ("declining", "peak_early") else _DIM
        icon = _TICK if status == "defined" else _WAVE if status == "mentioned" else _CROSS
        click.echo(f"  {c}{icon}{_R} {term:<20} {_DIM}{spark}{_R} {tc}{arrow}{_R}  {c}{status}{_R}")

    # balance
    bias = report.balance["bias"]
    if bias > 1.0:
        bc = _YEL if bias < 3.0 else _RED
        click.echo(f"\nBALANCE:  {bc}bias={bias:.1f}x toward '{report.balance['biased_toward']}'{_R}")

    # glossary
    has_defs = {k: v for k, v in report.glossary.items() if v}
    if has_defs:
        click.echo(f"\nGLOSSARY ({len(has_defs)}/{len(report.glossary)} terms):")
        for term, defn in list(has_defs.items())[:5]:
            snippet = (defn[:90] + "...") if defn and len(defn) > 90 else defn
            click.echo(f"  {term}: {_DIM}{snippet}{_R}")

    # milestones tree
    if report.milestone_trends:
        click.echo(f"\nMILESTONES:")
        for ms_name, mt in report.milestone_trends.items():
            is_current = ms_name == report.active_milestone
            cur_tag = f"  {_GRN}<- current{_R}" if is_current else ""
            ms_c = _GRN if is_current else _DIM
            click.echo(f"  {ms_c}{ms_name}{_R}{cur_tag}")
            marker_items = list(mt.get("markers", {}).items())
            for idx, (marker, mtr) in enumerate(marker_items):
                is_last = idx == len(marker_items) - 1
                branch = _u("└─", "+-") if is_last else _u("├─", "+-")
                indent = _u("   ", "   ") if is_last else _u("│  ", "|  ")
                spark = mtr.get("spark", "·····")
                trend = mtr.get("trend", "absent")
                active_marker = mtr.get("recent", 0) > 0
                if trend == "absent":
                    status = f"{_DIM}absent{_R}"
                elif active_marker:
                    status = f"{_GRN}active{_R}"
                else:
                    status = f"{_DIM}seen{_R}"
                click.echo(f"   {branch} {marker:<18} {_DIM}{spark}{_R}  {status}")

    # verification
    if report.verification_fails or report.verification_trends:
        click.echo(f"\nVERIFICATION:")
        for term in (report.verification_trends or {}):
            vt = report.verification_trends[term]
            spark = vt.get("spark", "·····")
            trend = vt.get("trend", "")
            arrow = _TREND_ARROW.get(trend, " ")
            failed = term in report.verification_fails
            c = _RED if failed else _GRN
            icon = _CROSS if failed else _TICK
            tc = _RED if trend in ("declining", "peak_early") else _GRN if trend == "growing" else _DIM
            click.echo(f"  {c}{icon}{_R} {term:<20} {_DIM}{spark}{_R} {tc}{arrow}{_R}"
                       + (f"  {_RED}ABSENT{_R}" if failed else ""))

    # out of scope
    if report.oos_hits:
        click.echo(f"\n{_YEL}OUT OF SCOPE:{_R}")
        for term, count in report.oos_hits.items():
            ot = report.oos_trends.get(term, {})
            spark = ot.get("spark", "·····")
            trend = ot.get("trend", "")
            arrow = _TREND_ARROW.get(trend, " ")
            if trend == "declining":
                click.echo(f"  {_DIM}~ {term:<20} {spark} {arrow}  fading{_R}")
            elif term in report.oos_recent or trend == "growing":
                click.echo(f"  {_RED}! {term:<20} {spark} {arrow}  GROWING{_R}")
            else:
                click.echo(f"  {_YEL}~ {term:<20} {spark} {arrow}{_R}")

    # suggestions
    if report.suggestions:
        click.echo(f"\nSUGGESTED:")
        for sg in report.suggestions:
            click.echo(f"  {_ARR} {sg}")

    # machine-readable summary line (always last, parseable by autocheck/gates/scripts)
    _print_summary(report, target_milestones)
    click.echo()


# ── commands ──────────────────────────────────────────────────────────────────

@click.group()
def main():
    """Radogast - context drift monitor for AI agent sessions."""


# ── init ──────────────────────────────────────────────────────────────────────

@main.command("init")
@click.option("--dir", "init_dir", default=".", help="Directory to initialize (default: cwd).")
def init_cmd(init_dir):
    """Create .radogast/task.yaml by answering a few questions."""
    from radogast.target import Target, Milestone, Verification, target_to_yaml

    out_dir = Path(init_dir).resolve() / ".radogast"
    task_file = out_dir / "task.yaml"

    if task_file.exists():
        if not click.confirm(f"[radogast] {task_file} already exists. Overwrite?", default=False):
            click.echo("[radogast] aborted.")
            return

    click.echo(f"\n[radogast] Initializing project target in {out_dir.relative_to(Path(init_dir).resolve()) if init_dir == '.' else out_dir}\n")

    # ── goal ──────────────────────────────────────────────────────────────────
    goal = click.prompt("  Goal (one sentence describing what this session/project should achieve)")
    goal = goal.strip()

    # ── key terms ─────────────────────────────────────────────────────────────
    click.echo(f"\n  Key terms: concepts/modules/technologies that MUST appear in the context.")
    click.echo(f"  (comma-separated, or press Enter to auto-detect from goal)")
    raw_terms = click.prompt("  Key terms", default="").strip()
    if raw_terms:
        key_terms = [t.strip() for t in raw_terms.split(",") if t.strip()]
    else:
        t = derive_target(goal)
        key_terms = t.key_terms
        click.echo(f"  auto-detected: {', '.join(key_terms)}")

    # ── milestones ────────────────────────────────────────────────────────────
    click.echo(f"\n  Milestones: named stages of progress (e.g. design, implementation, testing).")
    click.echo(f"  (comma-separated, or press Enter to skip)")
    raw_ms = click.prompt("  Milestones", default="").strip()
    milestones: list[Milestone] = []
    if raw_ms:
        for ms_name in [m.strip() for m in raw_ms.split(",") if m.strip()]:
            click.echo(f"\n  Milestone '{ms_name}':")
            click.echo(f"  Marker words - words that appear in messages when this stage is active.")
            raw_markers = click.prompt(f"    Markers for '{ms_name}' (comma-separated, or Enter to skip)", default="").strip()
            markers = [m.strip() for m in raw_markers.split(",") if m.strip()] if raw_markers else []
            milestones.append(Milestone(name=ms_name, markers=markers))

    # ── verification ─────────────────────────────────────────────────────────
    click.echo(f"\n  Verification: terms that MUST appear in the context for the goal to be met.")
    click.echo(f"  (comma-separated, or press Enter to use key terms)")
    raw_f = click.prompt("  Mandatory terms", default="").strip()
    if raw_f:
        mandatory_terms = [t.strip() for t in raw_f.split(",") if t.strip()]
    else:
        mandatory_terms = key_terms[:3]
        click.echo(f"  using: {', '.join(mandatory_terms)}")

    # ── out of scope ──────────────────────────────────────────────────────────
    click.echo(f"\n  Out of scope: topics that should NOT appear / drift into.")
    click.echo(f"  (comma-separated, or press Enter to skip)")
    raw_oos = click.prompt("  Out of scope", default="").strip()
    out_of_scope = [s.strip() for s in raw_oos.split(",") if s.strip()] if raw_oos else []

    # ── write ─────────────────────────────────────────────────────────────────
    target = Target(
        goal=goal,
        key_terms=key_terms,
        milestones=milestones,
        verification=Verification(mandatory_terms=mandatory_terms),
        out_of_scope=out_of_scope,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    task_file.write_text(target_to_yaml(target), encoding="utf-8")

    click.echo(f"\n[radogast] {task_file} written.")
    click.echo(f"[radogast] To analyze: radogast analyze")
    click.echo(f"[radogast] To edit manually: {task_file}")
    click.echo()


# ── clear ────────────────────────────────────────────────────────────────────

@main.command("clear")
@click.option("--dir", "clear_dir", default=".", help="Project directory (default: cwd).")
@click.option("--yes", "-y", is_flag=True, help="Skip confirmation prompt.")
def clear_cmd(clear_dir, yes):
    """Remove .radogast/task.yaml so a new task can be initialized."""
    task_file = Path(clear_dir).resolve() / ".radogast" / "task.yaml"

    if not task_file.exists():
        click.echo("[radogast] no task.yaml found - nothing to clear.")
        return

    if not yes:
        click.echo(f"[radogast] will remove: {task_file}")
        if not click.confirm("Continue?", default=False):
            click.echo("[radogast] aborted.")
            return

    task_file.unlink()
    click.echo("[radogast] task.yaml removed.")
    click.echo("[radogast] Run 'radogast init' to define the next task.")


# ── session auto-detection ────────────────────────────────────────────────────

def _find_recent_session(agent: str | None = None) -> Path | None:
    """Return most recently modified yasna session for the current project."""
    from pathlib import Path as _Path
    index_dir = _Path.home() / ".yasna" / "index"
    if not index_dir.exists():
        return None

    cwd = str(_Path.cwd().resolve()).lower().replace("\\", "/").rstrip("/")

    candidates: list[tuple[float, _Path]] = []
    pattern = f"{agent}/*.txt" if agent else "**/*.txt"
    for f in index_dir.glob(pattern):
        try:
            from yasna.core import read_meta
            meta = read_meta(f)
            pp = meta.get("project_path", "").lower().replace("\\", "/").rstrip("/")
            # prefer exact project match; fall back to any session
            if pp == cwd or pp.startswith(cwd + "/") or cwd.startswith(pp + "/"):
                candidates.append((f.stat().st_mtime, f))
        except Exception:
            continue

    if not candidates:
        # no project match — return most recent overall
        for f in index_dir.glob(pattern):
            try:
                candidates.append((f.stat().st_mtime, f))
            except Exception:
                continue

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0], reverse=True)
    return candidates[0][1]


# ── analyze ───────────────────────────────────────────────────────────────────

@main.command("analyze")
@click.option("--target", "-t", "target_path", default=None,
              help="Path to target YAML (default: .radogast/task.yaml).")
@click.option("--input", "-i", "input_path", default=None,
              help="Path to messages file. Default: most recent yasna session.")
@click.option("--agent", "-a", default=None,
              help="Filter session search by agent (claude, gemini, etc).")
@click.option("--format", "-f", "fmt", default="text",
              type=click.Choice(["text", "json"]), help="Output format.")
@click.option("--config", "cfg_path", default=None, help="Config YAML override.")
def analyze_cmd(target_path, input_path, agent, fmt, cfg_path):
    """Analyze a session for context drift and term coverage."""
    cfg = _cfg.load()
    if cfg_path:
        with open(cfg_path) as f:
            cfg.update(yaml.safe_load(f) or {})

    if not target_path:
        found = _cfg.find_target()
        if not found:
            click.echo(
                "[radogast] no target found. Run 'radogast init' to create .radogast/task.yaml\n"
                "           or pass --target <file>",
                err=True,
            )
            sys.exit(1)
        target_path = str(found)
        click.echo(f"[radogast] using target: {found}", err=True)

    if not input_path:
        session = _find_recent_session(agent)
        if not session:
            click.echo(
                "[radogast] no indexed sessions found.\n"
                "           Run 'yasna index' first, or pass --input <file>.",
                err=True,
            )
            sys.exit(1)
        input_path = str(session)
        click.echo(f"[radogast] using session: {session}", err=True)

    target = load_target(target_path)
    messages = load_messages(input_path)
    if not messages:
        click.echo("[radogast] no messages found", err=True)
        sys.exit(1)

    report = analyze(messages, target, cfg)
    _print_report(report, target, fmt)

    if report.drift_status == "critical" or report.verification_fails:
        sys.exit(2)


@main.command()
@click.option("--target", "-t", "target_path", default=None,
              help="Path to target YAML (default: .radogast/task.yaml).")
@click.option("--dir", "-d", "watch_dir", default=None,
              help="Directory to watch (default: ~/.yasna/index/ with auto yasna index).")
@click.option("--interval", default=5, help="Poll interval in seconds.")
@click.option("--format", "-f", "fmt", default="text",
              type=click.Choice(["text", "json"]))
def watch(target_path, watch_dir, interval, fmt):
    """Watch a directory for session updates and re-analyze on change.

    Without --dir: uses ~/.yasna/index/ and runs 'yasna index' before each cycle.
    With --dir: watches that directory as-is, no yasna index step.
    """
    import subprocess
    cfg = _cfg.load()
    if not target_path:
        found = _cfg.find_target()
        if not found:
            click.echo("[radogast] no target found. Run 'radogast init' or pass --target.", err=True)
            sys.exit(1)
        target_path = str(found)
        click.echo(f"[radogast] using target: {found}", err=True)
    target = load_target(target_path)

    auto_yasna = watch_dir is None
    if auto_yasna:
        watch_dir = str(Path.home() / ".yasna" / "index")
        click.echo(f"[radogast] mode: auto  (yasna index + {watch_dir})", err=True)
    else:
        click.echo(f"[radogast] mode: manual  ({watch_dir})", err=True)

    watch_path = Path(watch_dir)
    watch_path.mkdir(parents=True, exist_ok=True)
    last_mtime: dict[Path, float] = {}

    click.echo(f"[radogast] interval: {interval}s - Ctrl+C to stop", err=True)
    tick = 0
    _SPIN = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏" if _UTF8 else "-\\|/"
    try:
        while True:
            if auto_yasna:
                click.echo("\r  [1/2] yasna index...                    ", nl=False, err=True)
                try:
                    subprocess.run(["yasna", "index"], capture_output=True, timeout=30)
                except FileNotFoundError:
                    click.echo("\n[radogast] warning: yasna not found - skipping index step", err=True)
                    auto_yasna = False
                except subprocess.TimeoutExpired:
                    click.echo("\n[radogast] warning: yasna index timed out", err=True)
                click.echo("\r  [2/2] scanning sessions...              ", nl=False, err=True)

            changed = []
            for fpath in sorted(
                list(watch_path.glob("**/*.json")) +
                list(watch_path.glob("**/*.txt"))
            ):
                mtime = fpath.stat().st_mtime
                if last_mtime.get(fpath) != mtime:
                    last_mtime[fpath] = mtime
                    changed.append(fpath)

            if changed:
                for fpath in changed:
                    click.echo(f"\n[radogast] changed: {fpath.name}", err=True)
                    try:
                        messages = load_messages(str(fpath))
                        if messages:
                            report = analyze(messages, target, cfg)
                            _print_report(report, target, fmt)
                        else:
                            click.echo(f"  [skip] no messages in {fpath.name}", err=True)
                    except Exception as e:
                        click.echo(f"  [skip] {fpath.name}: {e}", err=True)
            else:
                spin = _SPIN[tick % len(_SPIN)]
                ts = time.strftime("%H:%M:%S")
                click.echo(f"\r  {spin} watching {watch_dir}  {ts}  (next in {interval}s)  ",
                           nl=False, err=True)
                tick += 1

            time.sleep(interval)
    except KeyboardInterrupt:
        click.echo("\n[radogast] stopped")


@main.group()
def target():
    """Target management commands."""


@target.command("derive")
@click.argument("prompt_text", required=False, default=None)
@click.option("--output", "-o", default=None, help="Write YAML to this file.")
@click.option("--embed", "use_embed", is_flag=True,
              help="Rank key terms by embedding-centrality (closest to the whole "
                   "text's own embedding) instead of first-appearance-in-text order. "
                   "Much better when prompt_text is a composed meta-prompt (the real "
                   "task doesn't come first in the string) -- see "
                   "derive_target_embedded()'s own docstring for a worked example. "
                   "Falls back to the plain heuristic if sentence-transformers/the "
                   "model aren't available (pip install \"radogast[embed]\").")
@click.option("--model", "model_name", default="auto",
              help="Embedding model for --embed: auto (bge-small with radogast[embed], else an Ollama "
                   "embedding model), a sentence-transformers name, or ollama://name[@host].")
@click.option("--reference", "reference_text", default=None,
              help="With --embed, rank key terms by relevance to THIS (short) text "
                   "instead of to PROMPT_TEXT's own centroid -- PROMPT_TEXT still "
                   "supplies every candidate word. Use when PROMPT_TEXT is a large, "
                   "implementation-heavy document (e.g. a whole plan tree): it would "
                   "otherwise be dominated by generic architecture vocabulary "
                   "(\"protocols\", \"concurrency\", \"scalability\") that's simply "
                   "what most of a deep technical tree talks about, regardless of the "
                   "project's actual domain. Pass the project's own short root-task "
                   "description here so terms are ranked by relevance to WHAT the "
                   "project is about, not by centrality within a document that mostly "
                   "discusses HOW to build it -- see derive_target_embedded()'s own "
                   "docstring for the full reasoning.")
def target_derive(prompt_text, output, use_embed, model_name, reference_text):
    """Auto-generate a minimal target YAML from a plain-text prompt.

    PROMPT_TEXT may be omitted to read from stdin instead -- needed for
    anything long (e.g. a whole plan tree's worth of text): a command-line
    argument has an OS-level length ceiling (confirmed live on Windows,
    CreateProcess fails outright around tens of KB with "The filename or
    extension is too long"), stdin has no such limit."""
    if prompt_text is None:
        prompt_text = sys.stdin.read()
    t = None
    if use_embed:
        t = derive_target_embedded(prompt_text, model_name, reference_text=reference_text)
        if t is None:
            click.echo(
                "[radogast] --embed unavailable (pip install \"radogast[embed]\", or an Ollama embedding model) "
                "-- falling back to the plain heuristic", err=True,
            )
    if t is None:
        t = derive_target(prompt_text)
    yaml_text = target_to_yaml(t)
    if output:
        Path(output).write_text(yaml_text, encoding="utf-8")
        click.echo(f"[radogast] target saved {_ARR} {output}")
    else:
        click.echo(yaml_text)


@target.command("validate")
@click.argument("target_path")
def target_validate(target_path):
    """Check that a target YAML has the required fields."""
    try:
        t = load_target(target_path)
        issues = []
        if not t.goal:
            issues.append("missing: goal")
        if not t.key_terms:
            issues.append("warning: no key_terms")
        if not t.verification.mandatory_terms:
            issues.append("warning: no verification.mandatory_terms")
        if issues:
            for i in issues:
                click.echo(f"  {_CROSS if i.startswith('missing') else '!'} {i}")
        else:
            click.echo(f"[radogast] {target_path} - valid {_TICK}")
            click.echo(f"  goal: {t.goal[:80]}")
            click.echo(f"  key_terms: {len(t.key_terms)}")
            click.echo(f"  milestones: {len(t.milestones)}")
    except Exception as e:
        click.echo(f"[radogast] error: {e}", err=True)
        sys.exit(1)


# ── plan (deepagent_md / deepagent_tree tree analysis) ─────────────────────────

@main.group()
def plan():
    """Analyze a deepagent_md/deepagent_tree plan directory (index.md + item_*.md)
    for cross-branch redundancy, out-of-scope drift, and key-term coverage --
    the tree-analysis counterpart to the conversation-analysis commands above.

    'plan analyze' takes --format text|json|csv (default text) -- see
    'radogast plan analyze --help' for what each one includes."""


def _resolve_plan_dir(arg: str) -> Path | None:
    """Resolve a plan-dir argument two ways, literal path first:

    1. `arg` as a literal path (absolute, or relative to cwd) that already
       contains index.md -- unchanged behavior, still works with a full path.
    2. `<cwd>/.1bcoder/planMD/<arg>` -- the deepagent_md/deepagent_tree/
       deepagent_spec naming convention (a bare plan name like "plan1"),
       so `radogast plan init plan1` works from a project root exactly the
       way `/flow deepagent_tree`'s own plan-naming already does, without
       typing `.1bcoder/planMD/...` out by hand every time.

    Returns None if neither resolves to a real plan directory (has its own
    index.md) -- callers print both attempted paths so the error is
    actionable instead of a bare "not found"."""
    literal = Path(arg)
    if literal.is_dir() and (literal / "index.md").is_file():
        return literal.resolve()
    candidate = Path.cwd() / ".1bcoder" / "planMD" / arg
    if candidate.is_dir() and (candidate / "index.md").is_file():
        return candidate.resolve()
    return None


@plan.command("init")
@click.argument("plan_dir")
def plan_init(plan_dir):
    """Create <plan_dir>/.radogast/task.yaml, seeded from index.md.

    <plan_dir> can be a full path, or (if cwd has a .1bcoder/ directory) a
    bare plan name like "plan1" -- resolved against .1bcoder/planMD/ the
    same way /flow deepagent_tree names its own plans.

    Same wizard shape as `radogast init`, except the goal/key-terms starting
    point comes from index.md's own text (via the same no-LLM derive_target()
    heuristic already used there) instead of a typed sentence -- out-of-scope
    is still a human decision, asked explicitly, not inferred."""
    from radogast.target import Target, Verification, target_to_yaml

    plan_path = _resolve_plan_dir(plan_dir)
    if plan_path is None:
        click.echo(
            f"[radogast] no index.md found. Tried:\n"
            f"  {Path(plan_dir).resolve()}\n"
            f"  {Path.cwd() / '.1bcoder' / 'planMD' / plan_dir}\n"
            f"-- not a deepagent_md/deepagent_tree plan directory, or wrong name?",
            err=True,
        )
        sys.exit(1)
    index_path = plan_path / "index.md"

    out_dir = plan_path / ".radogast"
    task_file = out_dir / "task.yaml"
    if task_file.exists():
        if not click.confirm(f"[radogast] {task_file} already exists. Overwrite?", default=False):
            click.echo("[radogast] aborted.")
            return

    index_text = index_path.read_text(encoding="utf-8")
    click.echo(f"\n[radogast] Initializing plan target from {index_path.name}\n")
    preview = index_text[:400] + ("..." if len(index_text) > 400 else "")
    click.echo(f"  {_DIM}{preview}{_R}\n")

    derived = derive_target(index_text)
    goal = derived.goal

    click.echo(f"  Key terms auto-detected: {', '.join(derived.key_terms) or '(none found)'}")
    raw_terms = click.prompt(
        "  Key terms (comma-separated, Enter to accept auto-detected)", default="",
    ).strip()
    key_terms = [t.strip() for t in raw_terms.split(",") if t.strip()] if raw_terms else derived.key_terms

    click.echo(f"\n  Out of scope: topics visible in index.md that should NOT be")
    click.echo(f"  elaborated further (e.g. a low-level protocol a branch shouldn't")
    click.echo(f"  reinvent). (comma-separated, or press Enter to skip)")
    raw_oos = click.prompt("  Out of scope", default="").strip()
    out_of_scope = [s.strip() for s in raw_oos.split(",") if s.strip()] if raw_oos else []

    click.echo(f"\n  Mandatory terms: must appear somewhere in the plan.")
    raw_f = click.prompt("  Mandatory terms (comma-separated, Enter to use key terms)", default="").strip()
    mandatory_terms = [t.strip() for t in raw_f.split(",") if t.strip()] if raw_f else key_terms[:3]

    target = Target(
        goal=goal,
        key_terms=key_terms,
        verification=Verification(mandatory_terms=mandatory_terms),
        out_of_scope=out_of_scope,
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    task_file.write_text(target_to_yaml(target), encoding="utf-8")

    click.echo(f"\n[radogast] {task_file} written.")
    click.echo(f"[radogast] To analyze: radogast plan analyze {plan_dir}")
    click.echo(f"[radogast] To edit manually: {task_file}")
    click.echo()


_CSV_FIELDS = [
    "id", "title", "coverage_ratio", "cumulative_coverage",
    "out_of_scope_hits", "nearest_id", "nearest_score", "cluster_id",
]


def _print_plan_report(report: PlanReport, threshold: float, show_all: bool, fmt: str):
    if fmt == "csv":
        import csv
        import io
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(_CSV_FIELDS)   # header row -- always first, per spec
        for n in report.nodes:
            near_id, near_score = n.nearest if n.nearest else ("", "")
            writer.writerow([
                n.id, n.title, n.coverage_ratio, n.cumulative_coverage,
                sum(n.out_of_scope_hits.values()), near_id, near_score,
                n.cluster_id if n.cluster_id is not None else "",
            ])
        click.echo(buf.getvalue(), nl=False)
        return

    if fmt == "json":
        out = {
            "plan_dir": report.plan_dir,
            "embeddings_available": report.embeddings_available,
            "mean_coverage": report.mean_coverage,
            "final_cumulative_coverage": report.final_cumulative_coverage,
            "total_out_of_scope_hits": report.total_out_of_scope_hits,
            "clusters": report.clusters,
            "term_appearances": [
                {"term": t.term, "rank": t.rank, "first_id": t.first_id}
                for t in report.term_appearances
            ],
            "nodes": [
                {
                    "id": n.id, "title": n.title,
                    "coverage_ratio": n.coverage_ratio,
                    "cumulative_coverage": n.cumulative_coverage,
                    "out_of_scope_hits": n.out_of_scope_hits,
                    "nearest": n.nearest,
                    "cluster_id": n.cluster_id,
                }
                for n in report.nodes
            ],
        }
        # ensure_ascii=True (default) deliberately, unlike _print_report's json
        # branch above -- confirmed on real data that generated node titles can
        # contain non-ASCII punctuation (an en-dash from a model's own output),
        # and Windows console output encoding isn't guaranteed to round-trip it;
        # \uXXXX-escaped JSON is valid regardless of the console's codepage.
        click.echo(json.dumps(out, indent=2))
        return

    click.echo(f"\n{_CYA}[radogast plan]{_R} {report.plan_dir}")
    click.echo(_SEP * 60)

    if not report.embeddings_available:
        click.echo(
            f"{_YEL}similarity/duplicate detection not available{_R}  "
            f"{_DIM}{_ARR}  pip install \"radogast[embed]\", or an Ollama embedding model (ollama pull granite-embedding:30m){_R}\n"
        )

    n_nodes = len(report.nodes)
    n_dup = sum(len(c) for c in report.clusters)
    click.echo(
        f"NODES: {n_nodes}   DUPLICATE CLUSTERS: {len(report.clusters)} "
        f"({n_dup} nodes involved)   OUT-OF-SCOPE HITS: {report.total_out_of_scope_hits}   "
        f"MEAN COVERAGE: {report.mean_coverage * 100:.0f}%   "
        f"FINAL CUMULATIVE COVERAGE: {report.final_cumulative_coverage * 100:.0f}%\n"
    )

    click.echo(f"{_DIM}LEGEND:{_R}")
    click.echo(f"{_DIM}  cov=NN%      key-term coverage for THIS node alone (0-100%, terms formally defined){_R}")
    click.echo(f"{_DIM}  cum=NN%      RUNNING coverage: union of terms defined by this node OR any earlier{_R}")
    click.echo(f"{_DIM}               one (tree order) -- a term counts once, re-defining it later doesn't{_R}")
    click.echo(f"{_DIM}               add again. Should approach 100% by the last node -- a low cov per{_R}")
    click.echo(f"{_DIM}               node is expected (no single section defines every term); a cum that{_R}")
    click.echo(f"{_DIM}               never climbs is the actual gap signal.{_R}")
    click.echo(f"{_DIM}  oos=N        out-of-scope term hits found in this node's own content{_R}")
    click.echo(f"{_DIM}  cl=N         which DUPLICATE CLUSTER (below) this node belongs to, or - if none{_R}")
    click.echo(f"{_DIM}  ~id (0.NN)   nearest OTHER node by embedding similarity, and its score{_R}")
    click.echo()

    if report.term_appearances:
        click.echo(f"{_CYA}KEY TERM FIRST APPEARANCE{_R}  (tree order, not alphabetical):")
        click.echo(f"  {'#':<4}{'WORD':<20}SECTION")
        for t in report.term_appearances:
            rank_str = f"{t.rank:<4}" if t.rank is not None else f"{_DIM}{'-':<4}{_R}"
            sec_str = t.first_id if t.first_id is not None else f"{_DIM}-{_R}"
            click.echo(f"  {rank_str}{t.term:<20}{sec_str}")
        click.echo()

    id_to_node = {n.id: n for n in report.nodes}
    if report.clusters:
        click.echo(f"{_YEL}DUPLICATE CLUSTERS{_R}  (similarity >= {threshold}):")
        for cidx, members in enumerate(report.clusters):
            click.echo(f"  cluster {cidx}:")
            for m in members:
                title = id_to_node[m].title if m in id_to_node else m
                click.echo(f"    {_RED}~{_R} {m:<10} {title}")
        click.echo()

    # Low per-node coverage_ratio is NOT flagged on its own -- confirmed (this
    # session) it's expected everywhere by design, a 5-way-even split scoring
    # ~20% per node is correct, not a defect. cumulative_coverage is the
    # metric with a real "problem" state (never climbing toward 100%), but
    # that's a trajectory over the whole tree, not a single-node threshold --
    # left to the human reading FINAL CUMULATIVE COVERAGE in the summary line
    # instead of an inherently arbitrary per-row cutoff.
    flagged = [n for n in report.nodes if n.cluster_id is not None or n.out_of_scope_hits]
    rows = report.nodes if show_all else flagged

    if rows:
        label = "ALL NODES" if show_all else "FLAGGED NODES"
        suffix = "" if show_all else f"/{n_nodes}"
        click.echo(f"{label} ({len(rows)}{suffix}):")
        for n in rows:
            cov_pct = int(n.coverage_ratio * 100)
            cov_c = _GRN if cov_pct >= 67 else _YEL if cov_pct >= 34 else _RED
            cov_str = f"{cov_c}cov={cov_pct:>3}%{_R}"

            cum_pct = int(n.cumulative_coverage * 100)
            cum_c = _GRN if cum_pct >= 90 else _YEL if cum_pct >= 50 else _RED
            cum_str = f"{cum_c}cum={cum_pct:>3}%{_R}"

            oos_count = sum(n.out_of_scope_hits.values())
            oos_c = _RED if oos_count > 0 else _DIM
            oos_str = f"{oos_c}oos={oos_count:<2}{_R}"

            if n.nearest:
                near_id, score = n.nearest
                near_c = _RED if score >= threshold else _DIM
                near_str = f"{near_c}~{near_id:<10} ({score:.2f}){_R}"
            else:
                near_str = f"{_DIM}{'-':<10}        {_R}"

            cl_c = _RED if n.cluster_id is not None else _DIM
            cl_val = str(n.cluster_id) if n.cluster_id is not None else "-"
            cl_str = f"{cl_c}cl={cl_val:<3}{_R}"

            title = (n.title[:40] + "...") if len(n.title) > 40 else n.title
            click.echo(f"  {n.id:<10} {title:<43} {cov_str}  {cum_str}  {oos_str}  {cl_str}  {near_str}")
    elif not show_all:
        click.echo(f"{_GRN}no flagged nodes{_R} -- pass --all to see the full list")

    click.echo()


@plan.command("analyze")
@click.argument("plan_dir")
@click.option("--target", "-t", "target_path", default=None,
              help="Path to target YAML (default: <plan_dir>/.radogast/task.yaml).")
@click.option("--threshold", default=0.85, type=float,
              help="Cosine similarity >= this counts as a duplicate cluster (default 0.85). "
                   "Not calibrated -- read the printed nearest-neighbor scores on a known "
                   "tree before trusting a cutoff.")
@click.option("--all", "show_all", is_flag=True, help="Show every node, not just flagged ones.")
@click.option("--format", "-f", "fmt", default="text", type=click.Choice(["text", "json", "csv"]),
              help="Output format (default: text). "
                   "text = colored console report: summary line, legend, KEY TERM FIRST "
                   "APPEARANCE table, DUPLICATE CLUSTERS breakdown, then the per-node table. "
                   "json = the full report structure (summary counts, clusters, "
                   "term_appearances, every node's fields) -- for scripts/further processing. "
                   "csv = ONLY the main per-node table, header row first (id, title, "
                   "coverage_ratio, cumulative_coverage, out_of_scope_hits, nearest_id, "
                   "nearest_score, cluster_id) -- no clusters breakdown, no term-appearance "
                   "table, no legend -- use json if you need those too.")
def plan_analyze(plan_dir, target_path, threshold, show_all, fmt):
    """Analyze a plan directory for redundancy, out-of-scope drift, and coverage.

    <plan_dir> can be a full path, or (if cwd has a .1bcoder/ directory) a
    bare plan name like "plan1" -- see 'plan init' for the same resolution."""
    cfg = _cfg.load()
    plan_path = _resolve_plan_dir(plan_dir)
    if plan_path is None:
        click.echo(
            f"[radogast] no index.md found. Tried:\n"
            f"  {Path(plan_dir).resolve()}\n"
            f"  {Path.cwd() / '.1bcoder' / 'planMD' / plan_dir}\n"
            f"-- not a deepagent_md/deepagent_tree plan directory, or wrong name?",
            err=True,
        )
        sys.exit(1)

    if not target_path:
        found = plan_path / ".radogast" / "task.yaml"
        if not found.is_file():
            click.echo(
                f"[radogast] no target found. Run 'radogast plan init {plan_dir}' "
                f"first, or pass --target.", err=True,
            )
            sys.exit(1)
        target_path = str(found)
        click.echo(f"[radogast] using target: {found}", err=True)

    target = load_target(target_path)
    report = analyze_plan(str(plan_path), target, cfg, threshold=threshold)
    _print_plan_report(report, threshold, show_all, fmt)
