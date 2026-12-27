"""Projects service (E1/E3/E4) — register/bootstrap, state, tasks, decisions
CRUD, the commit notification, and the session-start renderer. E0 pattern:
plain functions, ``fn(db, ...) -> dict``, zero FastAPI/HTTP concepts; the
REST router, MCP tools, and future F-track UI are thin adapters over these.
"""
import re
import stat
import subprocess
import textwrap
import uuid
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import structlog
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.api.config import settings
from src.memory.models import Conversation, Decision, EpisodicMemory, Project, ProjectPassage, ProjectState, ProjectTask, ReviewQueue
from src.memory.tokens import count as count_tokens
from src.services.errors import ConflictError, NotFoundError, ValidationError

logger = structlog.get_logger("ice.services.projects")

HOOK_MARKER = "# installed by ICE (E3 reconcile-on-commit)"
HOOK_TEMPLATE = """#!/bin/sh
{marker}
# Notifies ICE of new commits; falls back to a marker file the poll job
# picks up when the app is down. Always exits 0 — never blocks a commit.
hash=$(git rev-parse HEAD)
curl -fsS -m 2 -X POST "http://localhost:8000/user-control/projects/{project_id}/commit" \\
     -H 'Content-Type: application/json' -d "{{\\"commit\\": \\"$hash\\"}}" \\
     >/dev/null 2>&1 || echo "$hash" > "$(git rev-parse --git-dir)/ice_pending_commit"
exit 0
"""


def _slugify(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug or "project"


def resolve_project(db: Session, ref) -> Project:
    """Project by UUID, slug, name, or a folder: the project whose code folder it is, or lies in."""
    try:
        proj = db.query(Project).filter_by(id=uuid.UUID(str(ref))).first()
        if proj:
            return proj
    except (ValueError, AttributeError, TypeError):
        pass
    proj = (db.query(Project).filter_by(slug=str(ref)).first()
            or db.query(Project).filter_by(name=str(ref)).first())
    if not proj and Path(str(ref)).is_absolute():
        inside = [(len(root), p) for p in db.query(Project).all() for root in folders(p) if Path(str(ref)).is_relative_to(root)]
        proj = max(inside, key=lambda i: i[0])[1] if inside else None
    if not proj:
        raise NotFoundError(f"Project not found: {ref}")
    return proj


def folders(project: Project) -> list[str]:
    """Its folders of code, or the one an agent worked in that ICE itself cannot read (ICE in Docker, before `ice code add`)."""
    seen_by_agent = (project.settings or {}).get("folder")
    return project.roots or ([seen_by_agent] if seen_by_agent else [])


def of_repository(db: Session, folder: str) -> Project:
    """The project of the repository an agent works in, made when there is none."""
    try:
        return resolve_project(db, folder)
    except NotFoundError:
        pass
    path, name = Path(folder), Path(folder).name or folder
    taken = lambda name: db.query(Project).filter((Project.name == name) | (Project.slug == _slugify(name))).first() is not None
    if taken(name):
        name = f"{path.parent.name} {name}".strip()
    first, n = name, 2
    while taken(name):
        name, n = f"{first} {n}", n + 1
    made = register_project(db, name, folder if path.is_dir() else None)
    project = db.get(Project, uuid.UUID(made["project_id"]))
    if not project.roots:
        project.settings = {**(project.settings or {}), "folder": folder}
        db.commit()
    return project


# ── Registration + bootstrap (USER-REQUIRED entry point) ────────────────────

def install_hook(project: Project) -> dict:
    """Consent-installed post-commit hook (D5). Never overwrites a hook we
    didn't write; always report what happened."""
    root = Path(project.roots[0])
    git_dir_out = subprocess.run(
        ["git", "rev-parse", "--git-dir"], cwd=str(root),
        capture_output=True, text=True)
    if git_dir_out.returncode != 0:
        return {"installed": False, "reason": "not a git repository"}
    git_dir = Path(git_dir_out.stdout.strip())
    if not git_dir.is_absolute():
        git_dir = root / git_dir
    hook = git_dir / "hooks" / "post-commit"
    if hook.exists() and HOOK_MARKER not in hook.read_text(errors="replace"):
        return {"installed": False,
                "reason": "an existing post-commit hook was found — not "
                          "overwriting it; add the ICE curl line manually or "
                          "rely on the 10-min poll"}
    hook.parent.mkdir(parents=True, exist_ok=True)
    hook.write_text(HOOK_TEMPLATE.format(marker=HOOK_MARKER,
                                         project_id=project.id))
    hook.chmod(hook.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return {"installed": True, "path": str(hook)}


def register_project(db: Session, name: str, root: Optional[str] = None,
                     slug: Optional[str] = None,
                     install_git_hook: bool = False,
                     replay_git_log: bool = False) -> dict:
    """Register a repo root and bootstrap it: full E1b parse + E9 facts.
    Without a root it is a project of chats only (a thesis, a trip).
    Done = the returned report lists entities/edges/facts. git-log replay is
    OPTIONAL and off by default (heavy; F10 fast-forward semantics) — the
    flag is accepted and recorded now, honored when F10's importer lands."""
    from src.coding.code_graph import CodeExtractor
    from src.coding.project_facts import derive_project_facts
    from src.coding.reconciler import _git

    root_path = Path(root).expanduser().resolve() if root else None
    if root_path and not root_path.is_dir():
        raise ValidationError(f"root is not a directory: {root_path}")
    name = name.strip()
    if not name:
        raise ValidationError("project name required")
    # Known from an agent's sessions already, before ICE could read the folder: the same project, which now gets its code.
    project = next((p for p in db.query(Project).all() if not p.roots and folders(p) == [str(root_path)]), None) if root_path else None
    if project is None:
        if db.query(Project).filter_by(name=name).first():
            raise ValidationError(f"project name already registered: {name}")
        slug = _slugify(slug or name)
        if db.query(Project).filter_by(slug=slug).first():
            raise ValidationError(f"project slug already registered: {slug}")
        project = Project(name=name, slug=slug, roots=[str(root_path)] if root_path else [],
                          settings={"replay_git_log": bool(replay_git_log)})
        db.add(project)
    else:
        name, slug, project.roots = project.name, project.slug, [str(root_path)]
    db.flush()
    if root_path is None:
        db.add(ProjectState(project_id=project.id, updated_at=datetime.now(timezone.utc)))
        db.commit()
        logger.info("project_registered", project_id=str(project.id), chats_only=True)
        return {"status": "registered", "project_id": str(project.id), "name": name, "slug": slug, "root": None}
    state = db.get(ProjectState, project.id) or ProjectState(project_id=project.id)
    state.current_branch, state.last_reconciled_commit = _git(root_path, "branch", "--show-current"), _git(root_path, "rev-parse", "HEAD")
    state.updated_at = datetime.now(timezone.utc)
    db.add(state)
    db.commit()

    extractor = CodeExtractor(project)
    graph_stats = extractor.full_sync(db)
    fact_stats = derive_project_facts(db, project)

    hook_result = {"installed": False, "reason": "declined (poll fallback, ≤10 min lag)"}
    if install_git_hook:
        hook_result = install_hook(project)
        proj_settings = dict(project.settings or {})
        proj_settings["hook_installed"] = hook_result["installed"]
        project.settings = proj_settings
        db.commit()

    report = {
        "status": "registered",
        "project_id": str(project.id), "name": name, "slug": slug,
        "root": str(root_path),
        "graph": graph_stats, "facts": fact_stats, "hook": hook_result,
        "replay_git_log": bool(replay_git_log),
    }
    logger.info("project_registered", **{k: v for k, v in report.items()
                                         if k not in ("graph", "facts")})
    return report


def change_project(db: Session, ref, *, name: Optional[str] = None, kept_apart: Optional[bool] = None, keep_sessions: Optional[bool] = None) -> dict:
    """Its name, whether chats outside it may use what is in it, and whether what is said to coding agents in its folder is kept."""
    project = resolve_project(db, ref)
    if name is not None:
        name = " ".join(name.split())
        if not name:
            raise ValidationError("project name required")
        if db.query(Project).filter(Project.name == name, Project.id != project.id).first():
            raise ValidationError(f"project name already registered: {name}")
        project.name = name
    if kept_apart is not None:
        project.settings = {**(project.settings or {}), "kept_apart": kept_apart}
    if keep_sessions is not None:
        project.settings = {**(project.settings or {}), "keep_sessions": keep_sessions}
    db.commit()
    return project_status(db, project.id)


def remove_project(db: Session, ref, dry_run: bool = False) -> dict:
    """The project goes, with its goal, tasks, decisions, notes and code map. Its chats stay, and so does the folder on disk."""
    project = resolve_project(db, ref)
    key = {"p": project.id}
    counts = {what: db.execute(text(f"SELECT count(*) FROM {table} WHERE project_id = :p"), key).scalar() for what, table in (
        ("chats_kept", "conversations"), ("tasks", "tasks"), ("decisions", "decisions"), ("notes", "memory_slots"), ("code_and_facts", "codex_entities"),
        ("document_passages", "project_passages"))}
    if dry_run:
        return {"project": project.name, "dry_run": True, **counts}
    for root in project.roots or []:
        _remove_hook(Path(root), project.id)
    db.execute(text("UPDATE conversations SET project_id = NULL, memory_scope_type = CASE memory_scope_type WHEN 'project' THEN 'auto' ELSE memory_scope_type END "
                    "WHERE project_id = :p"), key)
    ours = "(SELECT id FROM codex_entities WHERE project_id = :p)"
    db.execute(text(f"DELETE FROM codex_edges WHERE source_id IN {ours} OR target_id IN {ours}"), key)
    db.execute(text(f"DELETE FROM codex_fact_entities WHERE entity_id IN {ours}"), key)
    db.execute(text(f"DELETE FROM codex_events WHERE entity_id IN {ours}"), key)
    db.execute(text("UPDATE decisions SET superseded_by = NULL WHERE project_id = :p"), key)
    db.execute(text("UPDATE project_state SET last_task_id = NULL WHERE project_id = :p"), key)
    for table in ("codex_entities", "decisions", "tasks", "memory_slots", "project_state"):
        db.execute(text(f"DELETE FROM {table} WHERE project_id = :p"), key)
    db.execute(text("DELETE FROM projects WHERE id = :p"), key)
    db.commit()
    logger.info("project_removed", project_id=str(key["p"]), **counts)
    return {"removed": True, **counts}


def _remove_hook(root: Path, project_id) -> None:
    """Take back the commit hook ICE put there, if it is still ICE's and this project's."""
    git_dir = subprocess.run(["git", "rev-parse", "--git-dir"], cwd=str(root), capture_output=True, text=True) if root.is_dir() else None
    if git_dir is None or git_dir.returncode != 0:
        return
    hook = root / git_dir.stdout.strip() / "hooks" / "post-commit"
    if hook.exists() and hook.read_text(errors="replace") == HOOK_TEMPLATE.format(marker=HOOK_MARKER, project_id=project_id):
        hook.unlink()


def list_projects(db: Session) -> list[dict]:
    out = []
    for p in db.query(Project).order_by(Project.created_at).all():
        state = db.query(ProjectState).filter_by(project_id=p.id).first()
        out.append({
            "project_id": str(p.id), "name": p.name, "slug": p.slug,
            "roots": p.roots, "settings": p.settings or {},
            "goal": state.goal if state else None,
            "current_branch": state.current_branch if state else None,
            "last_reconciled_commit": state.last_reconciled_commit if state else None,
        })
    return out


def project_status(db: Session, ref) -> dict:
    from src.memory.models import CodexEntity
    project = resolve_project(db, ref)
    state = db.query(ProjectState).filter_by(project_id=project.id).first()
    counts = {
        "code_entities": db.query(CodexEntity).filter_by(
            project_id=project.id, source="static_analysis").count(),
        "facts": db.query(CodexEntity).filter_by(
            project_id=project.id, source="derived").count(),
        "decisions_active": db.query(Decision).filter(
            Decision.project_id == project.id,
            Decision.valid_until.is_(None)).count(),
        "tasks_open": db.query(ProjectTask).filter(
            ProjectTask.project_id == project.id,
            ProjectTask.status.in_(("pending", "active"))).count(),
        "documents": documents(db, project.id),
    }
    return {
        "project_id": str(project.id), "name": project.name,
        "slug": project.slug, "roots": project.roots,
        "kept_apart": bool((project.settings or {}).get("kept_apart")),
        "chats": [{"id": str(c.id), "title": c.title} for c in db.query(Conversation.id, Conversation.title).filter_by(project_id=project.id)],
        "unreachable": bool((project.settings or {}).get("unreachable")),
        "goal": state.goal if state else None,
        "current_branch": state.current_branch if state else None,
        "last_reconciled_commit": state.last_reconciled_commit if state else None,
        "last_session_at": state.last_session_at.isoformat()
        if state and state.last_session_at else None,
        **counts,
    }


def set_goal(db: Session, ref, goal: str) -> dict:
    project = resolve_project(db, ref)
    state = db.query(ProjectState).filter_by(project_id=project.id).first()
    if state is None:
        state = ProjectState(project_id=project.id)
        db.add(state)
    state.goal = goal
    state.updated_at = datetime.now(timezone.utc)
    db.commit()
    return {"status": "ok", "project": project.slug, "goal": goal}


def notify_commit(db: Session, ref, commit_hash: Optional[str] = None) -> dict:
    """The hook endpoint's engine: route the commit signal into the runtime's
    work-unit table. No runtime (headless tests) → reconcile inline."""
    from src.coding.reconciler import reconcile_project
    from src.workers.runtime import get_runtime
    project = resolve_project(db, ref)
    runtime = get_runtime()
    if runtime is not None:
        runtime.notify_work_unit("commit", project_id=str(project.id),
                                 commit_hash=commit_hash)
        return {"status": "queued", "project": project.slug}
    result = reconcile_project(db, project_id=project.id)
    return {"status": "reconciled_inline", "project": project.slug,
            "result": result.get("status")}


# ── Tasks CRUD ──────────────────────────────────────────────────────────────

def task_add(db: Session, ref, title: str, status: str = "pending") -> dict:
    project = resolve_project(db, ref)
    if not (title or "").strip():
        raise ValidationError("task title required")
    if status not in ("pending", "active"):
        raise ValidationError("new task status must be pending or active")
    now = datetime.now(timezone.utc)
    task = ProjectTask(project_id=project.id, title=title.strip(),
                       status=status, created_at=now, updated_at=now)
    db.add(task)
    db.flush()
    out = {"status": "ok", "task_id": str(task.id), "title": task.title}
    db.commit()
    return out


def task_list(db: Session, ref, status: Optional[str] = None) -> list[dict]:
    project = resolve_project(db, ref)
    q = db.query(ProjectTask).filter_by(project_id=project.id)
    if status:
        q = q.filter_by(status=status)
    return [
        {"task_id": str(t.id), "title": t.title, "status": t.status,
         "commits": len(t.commit_hashes or []),
         "created_at": t.created_at.isoformat(),
         "updated_at": t.updated_at.isoformat() if t.updated_at else None}
        for t in q.order_by(ProjectTask.updated_at.desc()).all()
    ]


def task_set_status(db: Session, task_id: str, status: str, ref=None) -> dict:
    """*ref*, when given, is the project the task must belong to."""
    if status not in ("pending", "active", "done", "dropped"):
        raise ValidationError(f"unknown task status: {status}")
    try:
        task = db.query(ProjectTask).filter_by(id=uuid.UUID(str(task_id))).first()
    except ValueError as exc:
        raise ValidationError("not a task id") from exc
    if task is None or (ref is not None and task.project_id != resolve_project(db, ref).id):
        raise NotFoundError(f"Task not found: {task_id}")
    task.status = status
    task.updated_at = datetime.now(timezone.utc)
    out = {"status": "ok", "task_id": str(task.id), "new_status": status}
    db.commit()
    return out


# ── Decisions CRUD (manual path; E8's extractor is the automatic one) ──────

def decisions_list(db: Session, ref, decision_type: Optional[str] = None,
                   include_superseded: bool = False, limit: int = 25) -> list[dict]:
    project = resolve_project(db, ref)
    q = db.query(Decision).filter_by(project_id=project.id)
    if not include_superseded:
        q = q.filter(Decision.valid_until.is_(None))
    if decision_type:
        q = q.filter_by(decision_type=decision_type)
    return [
        {"id": str(d.id), "decision": d.decision, "rationale": d.rationale,
         "type": d.decision_type, "files": d.files_affected or [],
         "since": d.valid_from.isoformat() if d.valid_from else None,
         "until": d.valid_until.isoformat() if d.valid_until else None,
         "superseded_by": str(d.superseded_by) if d.superseded_by else None}
        for d in q.order_by(Decision.valid_from.desc()).limit(limit).all()
    ]


def decision_add(db: Session, ref, decision: str, rationale: str = "",
                 decision_type: str = "decision",
                 files: Optional[list] = None) -> dict:
    """Manual decision entry (MCP `decisions_add` write path — applies
    immediately, D8). Goes through E8's `reconcile_and_insert`, so a manual
    entry dedupes and supersedes conflicting older decisions exactly like an
    extracted one. Status is E8's vocabulary — `recorded` | `duplicate`
    (nothing written, `existing` names the row) | `superseded` |
    `both_stand` (similar to `similar`, decided compatible — G77) — never a
    bare "ok": a caller writing a decision that collided with an active one
    needs to be told."""
    from src.workers.decision_extractor import _embed, reconcile_and_insert
    project = resolve_project(db, ref)
    if not (decision or "").strip():
        raise ValidationError("decision text required")
    if decision_type not in ("decision", "constraint", "incident"):
        raise ValidationError(f"unknown decision_type: {decision_type}")
    text_ = decision.strip()[:500]
    out = reconcile_and_insert(db, project.id, {
        "decision": text_,
        "rationale": (rationale or "").strip()[:1000],
        "alternatives_rejected": [],
        "files_affected": [str(f)[:300] for f in (files or [])[:10]],
        "type": decision_type,
    }, _embed(text_), None, origin="manual")
    out["type"] = decision_type
    if out["status"] in ("recorded", "both_stand", "superseded"):
        from src.workers.runtime import get_runtime
        if runtime := get_runtime():
            runtime.enqueue("decision_facts", decision_id=out["id"])
    return out


def decision_keep(db: Session, ref, decision_id: str) -> dict:
    """Put a decision that a later one replaced back in use: both hold."""
    row = db.query(Decision).filter_by(id=uuid.UUID(str(decision_id)), project_id=resolve_project(db, ref).id).first()
    if row is None:
        raise NotFoundError(f"Decision not found: {decision_id}")
    row.valid_until, row.superseded_by = None, None
    db.commit()
    return {"id": str(row.id), "decision": row.decision}


# ── Session-start block (E4 D6) ─────────────────────────────────────────────

def make_trap(db: Session, offer: dict) -> Decision:
    """The person said yes: the rule is a trap from now on, with what had happened."""
    row = db.get(Decision, uuid.UUID(str(offer.get("decision_id"))))
    if row is None or row.valid_until is not None:
        raise ConflictError("this rule no longer holds, so it is no trap either")
    row.decision_type = "incident"
    story = "; ".join(offer[k].strip(" .") for k in ("happened", "showed") if (offer.get(k) or "nothing").strip(" .").lower() != "nothing")
    row.rationale = story[:1000] or row.rationale
    return row


def trap_offers(db: Session, project_id) -> list[ReviewQueue]:
    """The rules ICE asks about, oldest first, as far as they still hold."""
    rows = db.query(ReviewQueue).filter(ReviewQueue.item_type == "trap", ReviewQueue.status == "pending",
                                        ReviewQueue.item_content["project_id"].astext == str(project_id)).order_by(ReviewQueue.created_at).all()
    held = {str(i) for (i,) in db.query(Decision.id).filter(Decision.project_id == project_id, Decision.valid_until.is_(None))}
    return [row for row in rows if row.item_content.get("decision_id") in held]


def _diffstat_since(root: Path, since: Optional[datetime]) -> Optional[str]:
    from src.coding.reconciler import _git
    if since is None:
        return None
    # reflog-based @{<date>} — local single-user reality; errors → no diffstat.
    anchor = f"HEAD@{{{since.strftime('%Y-%m-%d %H:%M:%S')}}}"
    out = _git(root, "diff", "--stat", anchor, "HEAD")
    if not out:
        return None
    lines = out.splitlines()
    return "\n".join(lines[-6:]) if len(lines) > 6 else out


def _beginning_and_end(words: str, tokens: int) -> str:
    """*words* whole when they are short; otherwise how they begin and, longer, how they end: that is where an agent says what is left."""
    words = words.strip()
    if count_tokens(words) <= tokens:
        return words
    size = tokens * 4                                          # characters
    first, last = words[:size // 3].rsplit(None, 1)[0], words[-(size - size // 3):].split(None, 1)[-1]
    return f"{first}\n[…]\n{last}"


def stopped(db: Session, project: Project, but_not=None) -> Optional[dict]:
    """The last exchange of the project's other chats, as it was said. A summary of it leaves things out, and the next session pays for that.
    *but_not*: the chat that asks."""
    from src.memory.branches import versions
    from src.memory.source import source_units
    turns = (db.query(EpisodicMemory).join(Conversation, Conversation.id == EpisodicMemory.conversation_id)
             .filter(Conversation.project_id == project.id, Conversation.kind == "chat", EpisodicMemory.is_private.is_(False)))
    if but_not:
        turns = turns.filter(Conversation.id.notin_([*versions(db, [str(but_not)]), uuid.UUID(str(but_not))]))
    turn = turns.order_by(EpisodicMemory.timestamp.desc()).first()
    if turn is None:
        return None
    parts = {role: "\n".join(u.text for u in source_units(turn) if u.role == role).strip() for role in ("user", "assistant")}
    if not parts["assistant"]:
        parts["user"], _, parts["assistant"] = turn.raw_text.removeprefix("User: ").partition("\n\nAssistant:")
    return {"when": turn.timestamp.strftime("%Y-%m-%d %H:%M"), "asked": textwrap.shorten(parts["user"], 240, placeholder=" …"),
            "answered": _beginning_and_end(parts["assistant"], settings.project_stopped_tokens)}


def _not_committed(root: Path) -> list[str]:
    from src.coding.reconciler import _git
    return [line[3:] for line in (_git(root, "status", "--porcelain", strip=False) or "").splitlines() if line.strip()]


def session_start_data(db: Session, project: Project, but_not=None) -> dict:
    """The block's data: where the last session stopped, what is left, project_state + diffstat since last_session_at +
    open constraints + ≤3 pending/stale tasks + traps + ≤3 freshest decisions.
    Advances last_session_at only when it was itself stale past the session
    gap (rev 8: repeated renders inside one sitting don't move it)."""
    state = db.query(ProjectState).filter_by(project_id=project.id).first()
    now = datetime.now(timezone.utc)
    last_session = state.last_session_at if state else None
    root = Path(project.roots[0]) if project.roots else None

    constraints = db.query(Decision).filter(
        Decision.project_id == project.id,
        Decision.decision_type == "constraint",
        Decision.valid_until.is_(None),
    ).order_by(Decision.valid_from.desc()).limit(5).all()
    decisions = db.query(Decision).filter(
        Decision.project_id == project.id,
        Decision.decision_type == "decision",
        Decision.valid_until.is_(None),
    ).order_by(Decision.valid_from.desc()).limit(3).all()
    traps = db.query(Decision).filter(Decision.project_id == project.id, Decision.decision_type == "incident",
                                      Decision.valid_until.is_(None)).order_by(Decision.valid_from.desc()).limit(5).all()
    left = db.query(ProjectTask).filter(ProjectTask.project_id == project.id, ProjectTask.status == "left")
    left = left.filter(ProjectTask.updated_at >= now - timedelta(days=settings.project_left_days))
    open_left = left.filter(ProjectTask.said_done_at.is_(None))
    left_now = open_left.order_by(ProjectTask.updated_at.desc()).limit(settings.project_left_shown).all()
    said_then = _said_then(db, {t.source_batch for t in left_now})
    said_done = left.filter(ProjectTask.said_done_at.isnot(None)).order_by(ProjectTask.said_done_at.desc()).limit(3).all()
    tasks = db.query(ProjectTask).filter(
        ProjectTask.project_id == project.id,
        ProjectTask.status.in_(("active", "pending")),
    ).order_by(ProjectTask.updated_at.asc()).limit(3).all()

    last_task = None
    if state and state.last_task_id:
        t = db.query(ProjectTask).filter_by(id=state.last_task_id).first()
        last_task = t.title if t else None

    data = {
        "project": project.name, "slug": project.slug,
        "goal": state.goal if state else None,
        "branch": state.current_branch if state else None,
        "last_task": last_task,
        "last_session_at": last_session.isoformat() if last_session else None,
        "diffstat": _diffstat_since(root, last_session) if root else None,
        "stopped": stopped(db, project, but_not),
        "left": [{"title": t.title, "since": t.created_at.strftime("%Y-%m-%d"), "said": said_then.get(t.source_batch)} for t in left_now],
        "left_in_all": open_left.count(),
        "said_done": [t.title for t in said_done],
        "traps": [t.decision for t in traps],
        "constraints": [c.decision for c in constraints],
        "tasks": [{"title": t.title, "status": t.status,
                   "days_idle": int((now - t.updated_at).total_seconds() // 86400)
                   if t.updated_at else None} for t in tasks],
        "decisions": [{"decision": d.decision,
                       "since": d.valid_from.strftime("%Y-%m-%d")
                       if d.valid_from else None} for d in decisions],
        "documents": documents(db, project.id),
    }
    if state is not None and (
            last_session is None
            or now - last_session > timedelta(minutes=settings.session_gap_minutes)):
        state.last_session_at = now
        db.commit()
    return data


def render_session_start(data: dict, *, include_constraints=True) -> str:
    """Markdown renderer shared by the chat assembler and E7's
    ice://session-start resource (same block, two adapters)."""
    lines = [f"## Project: {data['project']} (branch: {data['branch'] or '?'})"]
    if data.get("goal"):
        lines.append(f"Goal: {data['goal']}")
    if data.get("last_task"):
        lines.append(f"Last worked task: {data['last_task']}")
    if data.get("stopped"):
        at = data["stopped"]
        lines.append(f"Where it stopped ({at['when']}). The person: \"{at['asked']}\" The answer:\n" + textwrap.indent(at["answered"], "> "))
    if data.get("left"):
        more = data["left_in_all"] - len(data["left"])
        # An agent asked to finish what was left took the rules below for unfinished work, so each heading says which it is.
        lines.append("Begun or agreed in earlier sessions and not finished, newest first" + (":" if more > 0 or data.get("tasks") else ". Nothing else is known to be open:"))
        lines += [f"- {t['title']} ({t['since']}" + (f", when the person said \"{textwrap.shorten(t['said'], 80, placeholder=' …')}\")" if t.get("said") else ")") for t in data["left"]] + ([f"- and {more} more"] if more > 0 else [])
    if data.get("said_done"):
        lines.append("Said to be finished, not committed yet:")
        lines += [f"- {title}" for title in data["said_done"]]
    if data.get("not_committed"):
        lines.append("Changed and not committed: " + ", ".join(data["not_committed"][:8]) + (f" and {len(data['not_committed']) - 8} more" if len(data["not_committed"]) > 8 else ""))
    if data.get("diffstat"):
        lines.append("Changes since last session:\n" + data["diffstat"])
    if include_constraints and data.get("constraints"):
        lines.append("Constraints (do not violate):")
        lines += [f"- {c}" for c in data["constraints"]]
    if data.get("documents"):
        lines.append("Its documents, searched with every question: " + ", ".join(data["documents"][:12])
                     + (f" and {len(data['documents']) - 12} more" if len(data["documents"]) > 12 else ""))
    if data.get("tasks"):
        lines.append("Open tasks:")
        lines += [f"- [{t['status']}] {t['title']}"
                  + (f" (idle {t['days_idle']}d)" if t.get("days_idle") else "")
                  for t in data["tasks"]]
    if data.get("traps"):
        lines.append("Traps. These rules hold here because something went wrong before; they are not work left to do:")
        lines += [f"- {t}" for t in data["traps"]]
    if include_constraints and data.get("decisions"):
        lines.append("Decided last. These hold; they are not work left to do:")
        lines += [f"- {d['decision']}"
                  + (f" (since {d['since']})" if d.get("since") else "")
                  for d in data["decisions"]]
    return "\n".join(lines)


def documents_now(db: Session, project_id) -> None:
    """Before an answer: an edited document is found as it is now, not as it was at the last commit."""
    from src.coding.reconciler import read_documents
    if project := db.get(Project, uuid.UUID(str(project_id))):
        read_documents(db, project, at_most=settings.project_documents_while_waiting)


def documents(db: Session, project_id) -> list[str]:
    """The project's own files that are read, the ones nearest to its main folder first."""
    return sorted((p for (p,) in db.query(ProjectPassage.path).filter_by(project_id=project_id).distinct()), key=lambda p: (p.count("/"), p.lower()))


def chat_session_start(db: Session, project_id, *, include_constraints=True, but_not=None) -> Optional[str]:
    """The assembler's one-call entry: rendered block or None. The model in a chat cannot look at the folder itself, so it is told what is not committed."""
    project = db.query(Project).filter_by(id=uuid.UUID(str(project_id))).first()
    if project is None:
        return None
    data = session_start_data(db, project, but_not)
    if project.roots and Path(project.roots[0]).is_dir():
        data["not_committed"] = _not_committed(Path(project.roots[0]))
    return render_session_start(data, include_constraints=include_constraints)


def _said_then(db: Session, batches) -> dict:
    """How the person's message began, for each exchange something was settled in: {batch_id: words}."""
    from src.memory.source import source_units
    found = {}
    for turn in db.query(EpisodicMemory).filter(EpisodicMemory.batch_id.in_([b for b in batches if b]), EpisodicMemory.is_private.is_(False)):
        units = source_units(turn)
        said = next((unit.text for unit in units if unit.role == "user"), "")
        if not said and turn.raw_text.startswith("User: ") and all(unit.role == "unknown" for unit in units):       # kept before the parts were marked
            said = turn.raw_text[len("User: "):].partition("\n\nAssistant:")[0]
        if said.strip():
            found[turn.batch_id] = textwrap.shorten(said, 160, placeholder=" …")
    return found


def _with_story(row: Decision) -> str:
    return f"{row.decision} (It went wrong before: {row.rationale})" if row.decision_type == "incident" and row.rationale else row.decision


def settled(db: Session, project_id, near=None) -> list[tuple[Optional[str], list[Decision]]]:
    """What was decided in a project and holds, nearest in meaning to *near* (a message's embedding) first, as far as `project_rules_tokens` reach: what was
    settled in one exchange together, under the beginning of what the person said then. A rule read out of an exchange may say "the file" without saying
    which; the person's own words do. Its limits are not among them: those go with every message whatever it is about (`chat_constraints`)."""
    rows = db.query(Decision).filter(Decision.project_id == uuid.UUID(str(project_id)), Decision.decision_type != "constraint", Decision.valid_until.is_(None))
    order = [Decision.embedding.cosine_distance(near).nulls_last()] if near is not None else []
    rows = rows.order_by(*order, Decision.valid_from.desc()).limit(100).all()
    said, groups, used = _said_then(db, {row.source_batch for row in rows}), {}, 0
    for row in rows:
        words = said.get(row.source_batch)
        key = row.source_batch if words else row.id
        used += count_tokens(_with_story(row)) + 2 + (count_tokens(words) + 4 if words and key not in groups else 0)
        if used > settings.project_rules_tokens:
            break
        groups.setdefault(key, (words, []))[1].append(row)
    return list(groups.values())


def settled_words(db: Session, project_id, near=None) -> str:
    """`settled` as a model reads it; empty when nothing was."""
    lines = [f"- When the person said \"{said}\": " + " ".join(map(_with_story, rows)) if said else f"- {_with_story(rows[0])}" for said, rows in settled(db, project_id, near)]
    return "Decided earlier in this project:\n" + "\n".join(lines) if lines else ""


def chat_rules(db: Session, project_id, near=None) -> str:
    """What holds in the project, for one message: its limits, then what was decided, nearest to the message first."""
    return "\n\n".join(filter(None, [chat_constraints(db, project_id), settled_words(db, project_id, near)]))


def chat_constraints(db: Session, project_id) -> str:
    """Standing constraints are required every request, independent of a sitting."""
    rows = db.query(Decision).filter(Decision.project_id == uuid.UUID(str(project_id)),
        Decision.decision_type == "constraint", Decision.valid_until.is_(None))
    return "\n".join(f"- {row.decision}" for row in rows.order_by(Decision.valid_from.desc()).limit(5))
