"""Chats as an app shows them: the list, one chat's messages with the memories each answer used, names and search."""
import uuid

from sqlalchemy import func, text
from sqlalchemy.orm import Session

from src.memory.models import Conversation, EpisodicMemory
from src.memory.source import source_units
from src.services import attachments
from src.services.chat_memory import uses
from src.services.errors import NotFoundError, ValidationError
from src.services.feedback import ratings


def _chat(db: Session, chat_id: str) -> Conversation:
    try:
        conv = db.query(Conversation).filter_by(id=uuid.UUID(str(chat_id)), kind="chat").first()
    except ValueError as exc:
        raise ValidationError("not a chat id") from exc
    if conv is None:
        raise NotFoundError("Chat not found")
    return conv


def list_chats(db: Session, limit: int = 50, offset: int = 0, search: str = "") -> list:
    """Newest first. *search* keeps the chats whose name or messages hold these words."""
    last = func.max(EpisodicMemory.timestamp)
    query = (db.query(Conversation, func.count(EpisodicMemory.id), last)
             .join(EpisodicMemory, EpisodicMemory.conversation_id == Conversation.id).filter(Conversation.kind == "chat")
             .group_by(Conversation.id))
    for word in search.split():
        like = "%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"
        query = query.filter(text("(conversations.title ILIKE :w OR EXISTS (SELECT 1 FROM episodic_memory e WHERE "
                                  "e.conversation_id = conversations.id AND e.raw_text ILIKE :w))").bindparams(w=like))
    rows = query.order_by(last.desc()).offset(max(0, offset)).limit(max(1, min(limit, 200))).all()
    return [dict(id=str(c.id), title=c.title, messages=n, last_message_at=at.isoformat() if at else None,
                 uses=uses(c)) for c, n, at in rows]


def chat_messages(db: Session, chat_id: str, limit: int = 100, before: str = "") -> dict:
    """One chat's exchanges, oldest first: the newest *limit*, or those before the exchange *before*."""
    conv = _chat(db, chat_id)
    query = db.query(EpisodicMemory).filter_by(conversation_id=conv.id)
    if before:
        mark = db.query(EpisodicMemory.timestamp).filter_by(id=uuid.UUID(before), conversation_id=conv.id).scalar()
        if mark is None:
            raise NotFoundError("Message not found in this chat")
        query = query.filter(EpisodicMemory.timestamp < mark)
    rows = query.order_by(EpisodicMemory.timestamp.desc()).limit(max(1, min(limit, 500))).all()
    said = lambda row, role: "\n".join(u.text for u in source_units(row) if u.role == role)
    rated, files = ratings(db, [r.id for r in rows]), attachments.of(db, [r.id for r in rows])
    return dict(id=str(conv.id), title=conv.title, uses=uses(conv),
                messages=[dict(id=str(r.id), at=r.timestamp.isoformat(), user=said(r, "user") or r.raw_text, assistant=said(r, "assistant"),
                               bookmarked=bool(r.is_bookmarked), memories=r.memories_used or [], files=files.get(str(r.id), []), rating=rated.get(str(r.id))) for r in reversed(rows)])


def rename_chat(db: Session, chat_id: str, title: str) -> dict:
    conv, title = _chat(db, chat_id), " ".join((title or "").split())
    if not title:
        raise ValidationError("a name cannot be empty")
    conv.title = title[:200]
    db.commit()
    return dict(id=str(conv.id), title=conv.title)
