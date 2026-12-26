"""What a person says about an answer or a memory: thumbs, "not true", "not in this chat". Each can be taken back."""
import uuid

from sqlalchemy.orm import Session

from src.memory.branches import versions
from src.memory.chat_ids import chat_uuid
from src.memory.models import CodexFact, ColdStorage, Conversation, EpisodicMemory, Feedback, ReviewQueue
from src.services.errors import NotFoundError, ValidationError

RATINGS = ("good", "wrong", "changed")


def _id(value, what: str) -> uuid.UUID:
    try:
        return uuid.UUID(str(value))
    except ValueError as exc:
        raise ValidationError(f"not a {what} id") from exc


def _chat_of(db: Session, message_id: uuid.UUID) -> uuid.UUID:
    for table in (EpisodicMemory, ColdStorage):
        chat = db.query(table.conversation_id).filter(table.id == message_id).scalar()
        if chat is not None:
            return chat
    raise NotFoundError("Message not found")


def _out(row: Feedback) -> dict:
    return dict(id=str(row.id), chat=str(row.conversation_id), message=str(row.message_id) if row.message_id else None, fact=str(row.fact_id) if row.fact_id else None,
                verdict=row.verdict, note=row.note, noticed_by_ice=row.noticed_by_ice, at=row.created_at.isoformat())


def rate(db: Session, message_id: str, verdict: str, note: str = "") -> dict:
    """The person's word on one answer; it takes the place of an earlier one. `none` takes it back."""
    message, note = _id(message_id, "message"), " ".join((note or "").split())
    if verdict not in (*RATINGS, "none"):
        raise ValidationError(f"say one of: {', '.join(RATINGS)}, none")
    if len(note) > 500:
        raise ValidationError("at most 500 characters")
    chat = _chat_of(db, message)
    db.query(Feedback).filter(Feedback.message_id == message, Feedback.verdict.in_(RATINGS)).delete(synchronize_session=False)
    row = None
    if verdict != "none":
        row = Feedback(conversation_id=chat, message_id=message, verdict=verdict, note=note)
        db.add(row)
    db.commit()
    return _out(row) if row is not None else dict(message=str(message), verdict="none")


def ratings(db: Session, message_ids) -> dict:
    rows = db.query(Feedback).filter(Feedback.message_id.in_(message_ids), Feedback.verdict.in_(RATINGS)).order_by(Feedback.created_at).all() if message_ids else []
    return {str(r.message_id): dict(verdict=r.verdict, note=r.note, noticed_by_ice=r.noticed_by_ice) for r in rows}


def not_here(db: Session, chat_id: str, memory_id: str, undo: bool = False) -> dict:
    """Do not use this memory (a message or a fact) in this chat; other chats still may."""
    chat, memory = chat_uuid(chat_id), _id(memory_id, "memory")
    if db.get(Conversation, chat) is None:
        raise NotFoundError("Chat not found")
    fact = db.get(CodexFact, memory) is not None
    if not fact:
        _chat_of(db, memory)
    about = {"fact_id" if fact else "message_id": memory}
    db.query(Feedback).filter_by(verdict="not_here", **about).filter(Feedback.conversation_id.in_(versions(db, [chat]))).delete(synchronize_session=False)
    if not undo:
        db.add(Feedback(conversation_id=chat, verdict="not_here", **about))
    db.commit()
    return dict(chat=str(chat), memory=str(memory), used_here=undo)


def listed(db: Session, chat_id: str = "") -> list:
    """What was said, newest first."""
    query = db.query(Feedback)
    if chat_id:
        query = query.filter_by(conversation_id=chat_uuid(chat_id))
    return [_out(row) for row in query.order_by(Feedback.created_at.desc()).limit(500)]


def undo_noticed(db: Session, content: dict) -> dict:
    """Take back what ICE understood from a reply: the marks go, the facts it took out of use return."""
    from src.memory.facts import restore_fact
    marks = db.query(Feedback).filter(Feedback.id.in_([uuid.UUID(i) for i in content.get("marks") or []])).delete(synchronize_session=False)
    facts = sum(restore_fact(db, uuid.UUID(i)) for i in content.get("facts") or [])
    return dict(marks=marks, facts=facts)


def noticed(db: Session, limit: int = 50) -> list:
    """What ICE took out of use by itself because of something the person wrote, to look over and undo."""
    rows = (db.query(ReviewQueue).filter_by(item_type="said_not_true").order_by(ReviewQueue.created_at.desc()).limit(max(1, min(limit, 200))))
    out = []
    for r in rows:
        content = r.item_content or {}
        about = []
        for item in content.get("about") or []:
            row = db.get(CodexFact if item["kind"] == "codex" else EpisodicMemory, uuid.UUID(item["id"]))
            about.append({**item, "text": (row.text if item["kind"] == "codex" else row.raw_text)[:200] if row is not None else None})
        out.append(dict(id=str(r.id), status=r.status, at=r.created_at.isoformat(), about=about, **{k: content.get(k) for k in ("chat", "reply_means", "now")}))
    return out


def forget(db: Session, message_ids, chat_id=None) -> None:
    """Deleted messages take along what was said about them, and what ICE understood from them."""
    ids = [str(i) for i in message_ids]
    if ids:
        db.query(Feedback).filter(Feedback.message_id.in_([uuid.UUID(i) for i in ids])).delete(synchronize_session=False)
    seen = ReviewQueue.item_content["reply"].astext.in_(ids)
    if chat_id:
        seen = seen | (ReviewQueue.item_content["chat"].astext == str(chat_id))
    db.query(ReviewQueue).filter(ReviewQueue.item_type == "said_not_true", seen).delete(synchronize_session=False)
