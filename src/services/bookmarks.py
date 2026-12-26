"""Turn-level user-control service (E0): bookmarks, turn lookups, and
ice_remember's note branch.

Bookmarking promotes a turn to lossless + decay-immune and (C7) enqueues
fact extraction for it on the maintenance runtime — extract_facts's own
idempotency key makes a re-run a no-op.
"""
import hashlib
import uuid
from datetime import datetime, timezone
from typing import Optional

import structlog
from sqlalchemy.orm import Session

from src.memory.branches import said_in
from src.memory.models import Conversation, EpisodicMemory
from src.memory.source import single_provenance
from src.services.errors import NotFoundError
from src.workers.runtime import get_runtime

logger = structlog.get_logger("ice.services.bookmarks")

# ice_remember notes land in one dedicated conversation (deterministic id) —
# scope "auto" so they're globally retrievable like any non-private turn.
NOTES_CONVERSATION_ID = uuid.uuid5(uuid.NAMESPACE_URL, "ice://mcp-notes")


def _bookmark_out(turn: EpisodicMemory) -> dict:
    return {
        "id": str(turn.id),
        "timestamp": turn.timestamp.isoformat() if turn.timestamp else "",
        "raw_text": turn.raw_text[:200] + "…" if len(turn.raw_text) > 200 else turn.raw_text,
        "summary_text": turn.summary_text,
        "is_bookmarked": turn.is_bookmarked,
        "decay_immune": turn.decay_immune,
    }


def _enqueue_extraction(batch_id: str) -> None:
    job = "facts_extract"
    runtime = get_runtime()
    if runtime is not None:
        runtime.enqueue(job, batch_id=batch_id, priority=True)
    else:
        logger.error("maintenance_core_not_started_facts_extract_skipped",
                     batch_id=batch_id, job=job)


def bookmark_turn(db: Session, turn_id: str) -> dict:
    """C1: flag a turn bookmarked + lossless + decay-immune, then make sure
    fact extraction runs for it."""
    turn = db.query(EpisodicMemory).filter_by(id=uuid.UUID(turn_id)).first()
    if not turn:
        raise NotFoundError("Turn not found")
    turn.is_bookmarked = True
    turn.lossless_flag = True
    turn.decay_immune = True
    out = _bookmark_out(turn)          # capture before commit (expiry trap)
    batch_id = str(turn.batch_id)
    db.commit()
    _enqueue_extraction(batch_id)
    return out


def list_bookmarks(db: Session, conversation_id: Optional[str] = None) -> list[dict]:
    query = db.query(EpisodicMemory).filter_by(is_bookmarked=True)
    if conversation_id:
        query = query.filter(said_in(db, conversation_id))
    return [_bookmark_out(t) for t in
            query.order_by(EpisodicMemory.timestamp.desc()).all()]


def latest_turn(db: Session, conversation_id: str) -> dict:
    """TUI helper: the id of a conversation's most recent turn."""
    turn = db.query(EpisodicMemory).filter(said_in(db, conversation_id)).order_by(EpisodicMemory.timestamp.desc()).first()
    if not turn:
        raise NotFoundError("No turns found")
    return {"turn_id": str(turn.id)}


def notes_chat(project_id=None) -> uuid.UUID:
    """Where notes are kept: one chat of their own, and one in each project, so that what is said for a project is found there."""
    return uuid.uuid5(NOTES_CONVERSATION_ID, str(project_id)) if project_id else NOTES_CONVERSATION_ID


def store_note(db: Session, text: str, embedding=None, project_id=None, by: str = "user") -> EpisodicMemory:
    """*text*, told to ICE by the person (or, *by* "assistant", written down by an agent: never the person's own words) outside any chat: a bookmarked, decay-immune, lossless exchange in the
    dedicated notes conversation. The caller commits."""
    chat = notes_chat(project_id)
    conv = db.query(Conversation).filter_by(id=chat).first()
    if not conv:
        db.add(Conversation(id=chat, memory_scope_type="auto", project_id=project_id, title="Notes" if project_id else None))
        db.flush()
    now = datetime.now(timezone.utc)
    turn = EpisodicMemory(
        conversation_id=chat,
        batch_id=uuid.uuid4(),
        timestamp=now,
        topic_tags=[],
        intent_tags=[],
        context_reliance="Zero_Shot",
        raw_text=text,
        source_spans=single_provenance(text, by),
        embedding=embedding,
        lossless_flag=True,
        inject_raw=True,
        is_bookmarked=True,
        decay_immune=True,
        decay_score=1.0,
        idempotency_key=hashlib.sha256(
            f"mcp-note:{now.isoformat()}:{text}".encode()).hexdigest(),
    )
    db.add(turn)
    db.flush()
    return turn


def remember_note(db: Session, text: str, embedder=None, project_id=None, by: str = "user") -> dict:
    """ice_remember's bookmark branch (spec rev 6): keep *text* as a note and enqueue codex extraction — the same
    promotion bookmark_turn performs on chat turns."""
    embedding = None
    if embedder is not None:
        vec = embedder.encode(text, convert_to_tensor=False)
        embedding = vec.tolist() if hasattr(vec, "tolist") else list(vec)
    turn = store_note(db, text, embedding, project_id, by)
    out = {"id": str(turn.id), "conversation_id": str(turn.conversation_id),
           "stored": True, "bookmarked": True}   # capture before commit
    batch_id = str(turn.batch_id)
    db.commit()
    _enqueue_extraction(batch_id)
    return out
