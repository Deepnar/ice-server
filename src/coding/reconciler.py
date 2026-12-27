"""E3 — reconcile-on-commit (spec D5) + E11 — reconcile-on-read. Commit is
the semantic signal; polling is the fallback, never the design; the read-path
freshener (``freshen_working_tree``) covers what neither can: large in-session
work with no commits, where HEAD never moves and the graph would silently
drift from the working tree.

Trigger paths into ``reconcile_project`` (a cpu-lane runtime job — pure
git+DB, no LLM):

  1. consent-installed post-commit hook → POST /user-control/projects/{id}/
     commit → ``notify_work_unit("commit", ...)`` → the handler registered in
     ``create_core()`` enqueues this job (C7's reserved seam, zero runtime
     changes);
  2. hook fallback marker file ``$GIT_DIR/ice_pending_commit`` (written when
     the POST fails — app down) and plain HEAD drift, both picked up by
     ``poll_projects`` (interval job, 600s — the ≤10-min lag when the hook
     was declined).

Steps per commit-range since ``project_state.last_reconciled_commit``:
changed-file incremental re-parse (E1b) → hash-gated fact re-derive (E9) →
task linking → decision extraction over commit messages (cue-gated, enqueued
to the gpu-lane ``decision_extract`` job) → advance the state row. Stale-work
detection is NOT here — it's the maintenance agent's ``stale_work`` detector
(the worklist re-derives staleness itself; no parallel notifier).
"""
import hashlib
import subprocess
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

from src.api.config import settings
import structlog

from src.memory.models import Project, ProjectState, ProjectTask

logger = structlog.get_logger("ice.coding.reconciler")


# E11 throttle state, per process: project_id -> {"t": monotonic of the last
# git-status run, "sig": (path, mtime, size) digest of the last dirty set}.
# Per-process is enough — the cross-process race is the advisory lock's job.
_freshen_cache: dict = {}


def _git(root, *args, strip: bool = True):
    """Run git in *root*; None on any failure (callers treat git errors as
    'skip this step', never crash the reconcile). It only reads: the setting by which
    a repository can have a program of its own started for that is off."""
    try:
        proc = subprocess.run(["git", "-c", "core.fsmonitor=false", *args], cwd=str(root),
                              capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.warning("git_call_failed", args=args, error=str(exc))
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout.strip() if strip else proc.stdout


def marker_path(root) -> Path:
    git_dir = _git(root, "rev-parse", "--git-dir")
    base = Path(git_dir) if git_dir and Path(git_dir).is_absolute() \
        else Path(root) / (git_dir or ".git")
    return base / "ice_pending_commit"


def make_commit_handler(runtime):
    """The "commit" work-unit handler (registered by create_core): turn the
    signal into the reconcile event job — nothing else happens in-line."""
    def _handle_commit(project_id=None, commit_hash=None, **_):
        if not project_id:
            logger.warning("commit_work_unit_without_project")
            return
        runtime.enqueue("project_reconcile", project_id=str(project_id))
    return _handle_commit


def _mark_unreachable(db, project, state, reachable: bool) -> bool:
    """Track root reachability in project settings; tools read this to say so
    instead of silently serving a stale graph (spec §4)."""
    settings = dict(project.settings or {})
    if not reachable:
        if not settings.get("unreachable"):
            settings["unreachable"] = True
            project.settings = settings
            db.commit()
            logger.warning("project_unreachable", project=project.slug,
                           roots=project.roots)
        return False
    if settings.get("unreachable"):
        settings.pop("unreachable", None)
        project.settings = settings
        db.commit()
        logger.info("project_reachable_again", project=project.slug)
    return True


def read_documents(db, project, at_most=None) -> None:
    """The project's own documents as they are now (*at_most* new passages, when somebody waits). What goes wrong here does not stop the code map."""
    from src.coding import project_documents
    name = project.slug
    try:
        project_documents.sync(db, project, at_most=at_most)
    except Exception as exc:
        db.rollback()
        logger.warning("project_documents_not_read", project=name, reason=type(exc).__name__, error=str(exc)[:300])


def reconcile_project(db, project_id=None, force_full: bool = False) -> dict:
    """One reconcile pass for one project (D5 steps 1–5)."""
    from src.coding.code_graph import CodeExtractor
    from src.coding.project_facts import derive_project_facts

    project = db.query(Project).filter_by(id=uuid.UUID(str(project_id))).first()
    if project is None:
        logger.warning("reconcile_unknown_project", project_id=str(project_id))
        return {"status": "unknown_project"}
    state = db.query(ProjectState).filter_by(project_id=project.id).first()
    if state is None:
        state = ProjectState(project_id=project.id)
        db.add(state)
        db.flush()

    root = Path(project.roots[0]) if project.roots else None
    if root is None or not root.is_dir():
        _mark_unreachable(db, project, state, reachable=False)
        return {"status": "unreachable"}
    _mark_unreachable(db, project, state, reachable=True)

    read_documents(db, project)
    head = _git(root, "rev-parse", "HEAD")
    if head is None:
        logger.warning("reconcile_not_a_repo", project=project.slug)
        return {"status": "no_git"}
    branch = _git(root, "branch", "--show-current") or "(detached)"
    last = state.last_reconciled_commit

    # consume the hook's fallback marker regardless of outcome below
    try:
        marker_path(root).unlink(missing_ok=True)
    except OSError:
        pass

    if last == head and not force_full:
        if state.current_branch != branch:
            state.current_branch = branch
            state.updated_at = datetime.now(timezone.utc)
            db.commit()
        return {"status": "up_to_date", "head": head}

    # Changed files since last reconcile. Unknown old commit (force-push /
    # history rewrite) or no anchor yet → full re-parse fallback (spec §4).
    changed = None
    if last and not force_full:
        diff = _git(root, "diff", "--name-only", last, head, strip=False)
        if diff is not None:
            changed = [ln.strip() for ln in diff.splitlines() if ln.strip()]
        else:
            logger.warning("reconcile_unknown_base_full_reparse",
                           project=project.slug, last=last)

    extractor = CodeExtractor(project)
    if changed is None:
        graph_stats = extractor.full_sync(db)
        fact_stats = derive_project_facts(db, project)
        commits = [head]
    else:
        code_changed = [f for f in changed if extractor.reads(f)]
        graph_stats = extractor.sync_files(db, code_changed) if code_changed else {}
        fact_stats = derive_project_facts(db, project, changed_files=changed)
        rev_list = _git(root, "rev-list", f"{last}..{head}", strip=False)
        commits = [c.strip() for c in (rev_list or "").splitlines() if c.strip()] \
            or [head]

    from src.workers.open_work import close_committed
    if last and (committed := _git(root, "log", "-1", "--format=%cI", head)):
        close_committed(db, project.id, datetime.fromisoformat(committed))

    # D5 step 3: link the range's commits to the active task (active =
    # status 'active', else the most recent pending).
    task = (db.query(ProjectTask)
            .filter_by(project_id=project.id, status="active")
            .order_by(ProjectTask.updated_at.desc()).first()
            or db.query(ProjectTask)
            .filter_by(project_id=project.id, status="pending")
            .order_by(ProjectTask.updated_at.desc()).first())
    if task is not None:
        existing = set(task.commit_hashes or [])
        new_hashes = [c for c in commits if c not in existing]
        if new_hashes:
            task.commit_hashes = (task.commit_hashes or []) + new_hashes
            if changed:
                merged = set(task.files_changed or []) | set(changed)
                task.files_changed = sorted(merged)
            task.updated_at = datetime.now(timezone.utc)
            state.last_task_id = task.id

    # E8 at reconcile: what the commit messages settled. The model reads them in the gpu-lane decision_extract job, never in this one.
    from src.workers.runtime import get_runtime
    runtime = get_runtime()
    queued_msgs = 0
    for commit in commits[:settings.reconcile_max_commits_scanned]:
        msg = _git(root, "log", "-1", "--format=%B", commit)
        if not msg:
            continue
        if runtime is not None:
            about = dict(project_id=str(project.id), text_content=msg, origin=f"commit:{commit[:12]}", when=_git(root, "log", "-1", "--format=%cI", commit))
            runtime.enqueue("decision_extract", **about)
            runtime.enqueue("open_work", **about)
            queued_msgs += 1
        else:
            logger.info("commit_message_not_read", reason="no runtime", commit=commit[:12])

    state.last_reconciled_commit = head
    state.current_branch = branch
    state.updated_at = datetime.now(timezone.utc)
    db.commit()
    result = {"status": "reconciled", "head": head, "branch": branch,
              "changed_files": len(changed) if changed is not None else -1,
              "graph": graph_stats, "facts": fact_stats,
              "decision_msgs_queued": queued_msgs,
              "task_linked": str(task.id) if task else None}
    logger.info("project_reconciled", project=project.slug, **{
        k: v for k, v in result.items() if k not in ("graph", "facts")})
    return result


def poll_projects(db) -> dict:
    """The 10-min fallback (D5): for every registered project, reconcile when
    the hook's marker file exists or HEAD drifted past the state row."""
    out = {"checked": 0, "reconciled": 0}
    for project in db.query(Project).all():
        if not project.roots:                      # a project of chats only
            continue
        out["checked"] += 1
        root = Path(project.roots[0]) if project.roots else None
        state = db.query(ProjectState).filter_by(project_id=project.id).first()
        if root is None or not root.is_dir():
            if state is not None:
                _mark_unreachable(db, project, state, reachable=False)
            continue
        head = _git(root, "rev-parse", "HEAD")
        if head is None:
            continue
        marker = marker_path(root)
        drifted = state is None or state.last_reconciled_commit != head
        if marker.exists() or drifted:
            reconcile_project(db, project_id=project.id)
            out["reconciled"] += 1
        else:
            read_documents(db, project)                # edited but not committed, or the first reading was interrupted
    if out["reconciled"]:
        logger.info("project_poll", **out)
    return out


# ── E11: reconcile-on-read (working-tree freshness) ─────────────────────────

def _dirty_code_files(root, reads):
    """Changed/added/deleted/untracked files the map reads (*reads* says which), from
    ``git status --porcelain``; None when git itself fails (not a repo).
    A rename line contributes both sides — old path deletes, new creates."""
    out = _git(root, "status", "--porcelain", strip=False)
    if out is None:
        return None
    files = set()
    for line in out.splitlines():
        if len(line) < 4:
            continue
        path_part = line[3:]
        sides = path_part.split(" -> ") if " -> " in path_part else [path_part]
        for side in sides:
            rel = side.strip().strip('"')
            if reads(rel):
                files.add(rel)
    return sorted(files)


def _dirty_signature(root, files) -> str:
    """Stable digest over (path, mtime, size) — unchanged digest ⇒ the same
    edits are already in the graph, skip the reparse."""
    parts = []
    for rel in sorted(files):
        try:
            st = (root / rel).stat()
            parts.append((rel, st.st_mtime_ns, st.st_size))
        except OSError:                       # deleted file: presence is enough
            parts.append((rel, -1, -1))
    return hashlib.sha1(repr(parts).encode()).hexdigest()


def freshen_working_tree(db, project) -> dict:
    """E11: make the code graph match the working tree at the moment it is
    queried. Called by the SERVICE layer only (graph.where_symbol,
    retrieval's context_for under a project scope, the arch-doc render) so
    every adapter inherits it; episodic reads never trigger it.

    Cheap gate → throttle → the existing incremental ``sync_files``. MUST NOT
    advance ``project_state.last_reconciled_commit``: that stays a commit
    concept — the next real commit's ``reconcile_project`` re-runs over the
    same files idempotently."""
    from src.api.config import settings
    from src.coding.code_graph import CodeExtractor

    if not settings.reconcile_on_read:
        return {"status": "disabled"}
    entry = _freshen_cache.get(project.id)
    now = time.monotonic()
    if entry is not None and (
            now - entry["t"] < settings.reconcile_on_read_min_interval_seconds):
        return {"status": "throttled"}
    root = Path(project.roots[0]) if project.roots else None
    if root is None or not root.is_dir():
        return {"status": "unreachable"}
    read_documents(db, project, at_most=settings.project_documents_while_waiting)
    extractor = CodeExtractor(project)
    dirty = _dirty_code_files(root, extractor.reads)
    if dirty is None:
        return {"status": "no_git"}
    if not dirty:                       # clean/just-committed: one git status
        _freshen_cache[project.id] = {"t": now, "sig": ""}
        return {"status": "clean"}
    sig = _dirty_signature(root, dirty)
    if entry is not None and entry["sig"] == sig:
        _freshen_cache[project.id] = {"t": now, "sig": sig}
        return {"status": "unchanged", "dirty": len(dirty)}
    if len(dirty) > settings.reconcile_large_dirty_set:
        logger.warning("freshen_large_dirty_set", project=project.slug,
                       files=len(dirty))
    stats = extractor.sync_files(db, dirty)   # advisory-locked inside (D4)
    _freshen_cache[project.id] = {"t": time.monotonic(), "sig": sig}
    logger.info("working_tree_freshened", project=project.slug,
                dirty=len(dirty), **stats)
    return {"status": "freshened", "dirty": len(dirty), **stats}
