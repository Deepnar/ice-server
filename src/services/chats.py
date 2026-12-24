"""Chats as an app shows them: the list, one chat's messages with the memories each answer used, its versions, names and search."""
import uuid

import structlog
from sqlalchemy import func, text
from sqlalchemy.orm import Session

from src.memory.branches import said_in, tree, versions
from src.memory.models import ColdStorage, Conversation, DocumentLink, EpisodicMemory
from src.memory.source import source_units
from src.services import attachments
from src.services.chat_memory import uses
from src.services.errors import ConflictError, NotFoundError, ValidationError
from src.services.feedback import ratings

logger = structlog.get_logger("ice.services.chats")


def _chat(db: Session, chat_id: str) -> Conversation:
    try:
        conv = db.query(Conversation).filter_by(id=uuid.UUID(str(chat_id)), kind="chat").first()
    except ValueError as exc:
        raise ValidationError("not a chat id") from exc
    if conv is None:
        raise NotFoundError("Chat not found")
    return conv


def list_chats(db: Session, limit: int = 50, offset: int = 0, search: str = "") -> list:
    """Newest first, a chat once whatever its versions: `id` is the one last written in, or with *search* the one that holds these words; `chat` is the same for all.
    *search* keeps the chats whose name or messages hold them."""
    last, chat = func.max(EpisodicMemory.timestamp), func.coalesce(Conversation.version_of, Conversation.id)
    query = (db.query(chat, func.count(EpisodicMemory.id), last)
             .join(EpisodicMemory, EpisodicMemory.conversation_id == Conversation.id).filter(Conversation.kind == "chat").group_by(chat))
    likes = ["%" + word.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%" for word in search.split()]
    for n, like in enumerate(likes):
        query = query.filter(text(f"coalesce(conversations.version_of, conversations.id) IN (SELECT coalesce(c.version_of, c.id) FROM conversations c WHERE c.title ILIKE :w{n} "
                                  f"OR EXISTS (SELECT 1 FROM episodic_memory e WHERE e.conversation_id = c.id AND e.raw_text ILIKE :w{n}))").bindparams(**{f"w{n}": like}))
    rows = query.order_by(last.desc()).offset(max(0, offset)).limit(max(1, min(limit, 200))).all()
    all_ = tree(db)
    of, out = all_.chats(), []
    for root, n, at in rows:
        known, use = of.get(root, []), root
        if len(known) > 1:
            said = [c for c in known if c in all_.last]
            use = all_.in_use(said)
            if likes and not _holds(db, use, likes):
                use = next((c for c in sorted(said, key=all_.last.get, reverse=True) if _holds(db, c, likes)), use)
            n = db.query(func.count(EpisodicMemory.id)).filter(said_in(db, use)).scalar()
        conv = db.get(Conversation, use)
        out.append(dict(id=str(use), chat=str(root), title=conv.title, messages=n, last_message_at=at.isoformat() if at else None, uses=uses(conv),
                        versions=max(1, len([c for c in known if c in all_.last]))))
    return out


def _holds(db: Session, conv_id, likes: list) -> bool:
    row = db.query(EpisodicMemory.id).filter(said_in(db, conv_id))
    return all(row.filter(EpisodicMemory.raw_text.ilike(like)).first() for like in likes)


def _points(db: Session, conv_id) -> dict:
    """exchange -> the conversations to open for each version of the message at that place, oldest first, and which of them is shown here."""
    all_ = tree(db, conv_id)
    mine = all_.chats().get(all_.chat(conv_id), [])
    said = [c for c in mine if c in all_.last]
    if len(said) < 2 and not (said and conv_id not in all_.last):
        return {}
    lines = {c: dict(all_.line(c)) for c in {*said, conv_id}}
    places = {}
    for c in said:                                   # every place where a version leaves the line it begins with
        parent, until, _ = all_.rows[c]
        if parent is not None:
            places.setdefault((parent, until), set()).add(c)
    out = {}
    for (parent, until), leaves in places.items():
        first = {}
        for c in {parent, *leaves}:
            query = db.query(EpisodicMemory.id, EpisodicMemory.timestamp).filter(EpisodicMemory.conversation_id == c)
            if c == parent and until is not None:
                query = query.filter(EpisodicMemory.timestamp > until)
            row = query.order_by(EpisodicMemory.timestamp).first()
            if row is not None:
                first[c] = row
        ways = []
        for c, (message, at) in sorted(first.items(), key=lambda x: x[1][1]):
            with_it = [v for v in said if c in lines[v] and (lines[v][c] is None or lines[v][c] >= at)]
            if with_it:
                ways.append((message, all_.in_use(with_it)))
        if len(ways) > 1:
            for n, (message, _) in enumerate(ways, 1):
                out[message] = dict(this=n, chats=[str(c) for _, c in ways])
    return out


def chat_messages(db: Session, chat_id: str, limit: int = 100, before: str = "") -> dict:
    """One chat's exchanges, oldest first: the newest *limit*, or those before the exchange *before*. A message with several versions says which one
    this is and which chat to open for each of the others."""
    conv = _chat(db, chat_id)
    query = db.query(EpisodicMemory).filter(said_in(db, conv.id))
    if before:
        mark = query.with_entities(EpisodicMemory.timestamp).filter(EpisodicMemory.id == _id(before)).scalar()
        if mark is None:
            raise NotFoundError("Message not found in this chat")
        query = query.filter(EpisodicMemory.timestamp < mark)
    rows = query.order_by(EpisodicMemory.timestamp.desc()).limit(max(1, min(limit, 500))).all()
    said = lambda row, role: "\n".join(u.text for u in source_units(row) if u.role == role)
    rated, files, points = ratings(db, [r.id for r in rows]), attachments.of(db, [r.id for r in rows]), _points(db, conv.id)
    return dict(id=str(conv.id), chat=str(conv.version_of or conv.id), title=conv.title, uses=uses(conv), begun_from=str(conv.branch_of) if conv.branch_of and not conv.version_of else None,
                messages=[dict(id=str(r.id), at=r.timestamp.isoformat(), user=said(r, "user") or r.raw_text, assistant=said(r, "assistant"),
                               bookmarked=bool(r.is_bookmarked), memories=r.memories_used or [], files=files.get(str(r.id), []), rating=rated.get(str(r.id)),
                               versions=points.get(r.id)) for r in reversed(rows)])


def _id(value) -> uuid.UUID:
    try:
        return uuid.UUID(str(value))
    except ValueError as exc:
        raise ValidationError("not a message id") from exc


def branch(db: Session, chat_id, *, instead_of=None, after=None, new_chat: bool = False, new_id: uuid.UUID | None = None) -> Conversation:
    """A conversation that begins with this chat's exchanges up to a place: before the message *instead_of*, or with the message *after* as its last.
    It is another version of the chat, or with *new_chat* a chat of its own. What the person chose for the chat goes with it."""
    conv = _chat(db, chat_id)
    if (instead_of is None) == (after is None):
        raise ValidationError("say one of: instead_of, after (a message id)")
    if new_id is not None and db.get(Conversation, new_id) is not None:
        raise ConflictError("There is a chat with this id already.")
    wanted, place = _id(instead_of or after), None
    for table in (EpisodicMemory, ColdStorage):
        place = place or db.query(table.conversation_id, table.timestamp).filter(table.id == wanted, said_in(db, conv.id, table)).first()
    if place is None:
        raise NotFoundError("Message not found in this chat")
    holder, until = place
    if instead_of:
        earlier = [t for table in (EpisodicMemory, ColdStorage) if (t := db.query(func.max(table.timestamp)).filter(table.conversation_id == holder, table.timestamp < until).scalar())]
        begins = db.get(Conversation, holder)
        if earlier:
            until = max(earlier)
        elif begins.branch_of:                       # the first message of a version: the new one begins where that one does
            holder, until = begins.branch_of, begins.branch_until
        else:
            until = None
    same = ("memory_scope_type", "cluster_ids", "included_conversation_ids", "excluded_conversation_ids", "excluded_cluster_ids", "used_elsewhere", "project_id", "sticky_model")
    made = Conversation(id=new_id or uuid.uuid4(), branch_of=holder, branch_until=until, version_of=None if new_chat else conv.version_of or conv.id,
                        title=None if new_chat else conv.title, **{name: getattr(conv, name) for name in same})
    db.add(made)
    db.flush()
    for link in db.query(DocumentLink).filter(DocumentLink.conversation_id == conv.id, DocumentLink.first_enabled_at <= place.timestamp).all():
        db.add(DocumentLink(document_id=link.document_id, conversation_id=made.id, enabled=link.enabled, first_enabled_at=link.first_enabled_at))
    db.commit()
    logger.info("chat_branched", conversation_id=str(made.id), begins_with=str(holder), new_chat=new_chat, from_the_start=until is None)
    return made


def rename_chat(db: Session, chat_id: str, title: str) -> dict:
    conv, title = _chat(db, chat_id), " ".join((title or "").split())
    if not title:
        raise ValidationError("a name cannot be empty")
    conv.title = title[:200]
    db.query(Conversation).filter(Conversation.id.in_(versions(db, [conv.id]))).update({"title": conv.title}, synchronize_session=False)
    db.commit()
    return dict(id=str(conv.id), title=conv.title)
