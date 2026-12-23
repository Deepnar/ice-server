"""What ICE believes, as an app shows it: each fact, the words it came from, what it replaced; correcting, removing, putting back.

Nothing here erases text. A removed or corrected fact is no longer used, and can be put back; the message it came from
stays in its chat until that chat is deleted.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import func, text
from sqlalchemy.orm import Session

from src.memory import facts as store
from src.memory.models import (
    CodexEntity,
    CodexFact,
    CodexFactEntity,
    CodexFactSource,
    Conversation,
)
from src.memory.source import digest
from src.services.bookmarks import NOTES_CONVERSATION_ID, store_note
from src.services.errors import ConflictError, NotFoundError, ValidationError

CORRECTS = "corrects:"            # a flag on the person's own sentence, with the id of the fact it corrects
STATES = {"current": CodexFact.valid_until.is_(None),
          "replaced": CodexFact.valid_until.is_not(None) & CodexFact.superseded_by.is_not(None),
          "removed": CodexFact.valid_until.is_not(None) & CodexFact.superseded_by.is_(None)}


def _fact(db: Session, fact_id: str) -> CodexFact:
    """The fact, if a message still backs it: one whose messages were deleted carries deleted text and is never shown."""
    try:
        fact = db.query(CodexFact).filter(CodexFact.id == uuid.UUID(str(fact_id)), store.has_source()).first()
    except ValueError as exc:
        raise ValidationError("not a fact id") from exc
    if fact is None:
        raise NotFoundError("Fact not found")
    return fact


def _out(fact: CodexFact) -> dict:
    state = "current" if fact.valid_until is None else "replaced" if fact.superseded_by else "removed"
    return dict(id=str(fact.id), text=fact.text, state=state, said_by=fact.speaker, said_at=fact.mentioned_at.isoformat(), times_said=fact.support_count,
                until=fact.valid_until.isoformat() if fact.valid_until else None, corrected_by_you=any(str(flag).startswith(CORRECTS) for flag in fact.flags or []))


def _correction(db: Session, fact: CodexFact):
    """The sentence the person put in this fact's place, if any: the latest one."""
    return (db.query(CodexFact).filter(CodexFact.flags.contains([f"{CORRECTS}{fact.id}"]), store.has_source())
            .order_by(CodexFact.created_at.desc()).first())


def list_facts(db: Session, search: str = "", chat_id: str = "", state: str = "current", limit: int = 50, offset: int = 0,
               entity_id: str = "") -> dict:
    """Newest first. *search* keeps the facts holding all these words, half-typed ones too; *chat_id*, those from one chat; *entity_id*, about one thing."""
    if state not in STATES:
        raise ValidationError(f"state is one of: {', '.join(STATES)}")
    query = db.query(CodexFact).filter(STATES[state], store.has_source())
    if chat_id:
        try:
            chat = uuid.UUID(str(chat_id))
        except ValueError as exc:
            raise ValidationError("not a chat id") from exc
        query = query.filter(CodexFact.id.in_(db.query(CodexFactSource.fact_id).filter_by(conversation_id=chat)))
    if entity_id:
        try:
            entity = uuid.UUID(str(entity_id))
        except ValueError as exc:
            raise ValidationError("not an entity id") from exc
        query = query.filter(CodexFact.id.in_(db.query(CodexFactEntity.fact_id).filter_by(entity_id=entity)))
    for word in search.split():
        query = query.filter(CodexFact.text.icontains(word, autoescape=True))
    total = query.with_entities(func.count(CodexFact.id)).scalar()
    rows = query.order_by(CodexFact.mentioned_at.desc(), CodexFact.id).offset(max(0, offset)).limit(max(1, min(limit, 200)))
    return dict(total=total, facts=[_out(f) for f in rows])


def one_fact(db: Session, fact_id: str) -> dict:
    """A fact with every message it came from, what it replaced, and what replaced it."""
    fact = _fact(db, fact_id)
    said = (db.query(CodexFactSource, Conversation.title).outerjoin(Conversation, Conversation.id == CodexFactSource.conversation_id)
            .filter(CodexFactSource.fact_id == fact.id).order_by(CodexFactSource.recorded_at).all())
    corrects = [flag[len(CORRECTS):] for flag in fact.flags or [] if str(flag).startswith(CORRECTS)]
    earlier = (db.query(CodexFact).filter((CodexFact.superseded_by == fact.id) | CodexFact.id.in_(corrects), store.has_source())
               .order_by(CodexFact.mentioned_at.desc()))
    later = (db.query(CodexFact).filter(CodexFact.id == fact.superseded_by, store.has_source()).first() if fact.superseded_by
             else _correction(db, fact) if fact.valid_until else None)
    about = (db.query(CodexEntity.canonical_name).join(CodexFactEntity, CodexFactEntity.entity_id == CodexEntity.id)
             .filter(CodexFactEntity.fact_id == fact.id).distinct().order_by(CodexEntity.canonical_name))
    return dict(**_out(fact), about=[name for name, in about], replaced=[_out(f) for f in earlier], replaced_by=_out(later) if later else None,
                sources=[dict(quote=s.quote, message_id=str(s.episodic_id) if s.episodic_id else None, chat_id=str(s.conversation_id) if s.conversation_id else None,
                              chat=title, at=s.recorded_at.isoformat() if s.recorded_at else None) for s, title in said])


def correct_fact(db: Session, fact_id: str, wording: str, embedder) -> dict:
    """The person's own sentence takes the fact's place. It is kept as something they told ICE, so it has a source like any other.

    A correction says the old fact was wrong, not that things changed. So the old one is taken out of use and not marked
    as replaced: the search shows a replaced fact as history ("earlier: …"), and a mistake is not history.
    """
    old, body = _fact(db, fact_id), " ".join((wording or "").split())
    if not body:
        raise ValidationError("a fact cannot be empty")
    if len(body) > 2000:
        raise ValidationError("a fact is one sentence, not a document (2,000 characters at most)")
    if old.valid_until is not None:
        raise ConflictError("only a current fact can be corrected")
    if body == old.text:
        raise ValidationError("that is what it already says")
    vector = [float(x) for x in embedder.encode(body, convert_to_tensor=False)]
    note, now = store_note(db, body, vector), datetime.now(timezone.utc)
    new = CodexFact(text=body, text_sha256=digest(body), speaker="user", modality="asserted", subject=old.subject, relation=old.relation, object="",
                    embedding=vector, confidence=1.0, mentioned_at=now, valid_from=old.valid_from, flags=[f"{CORRECTS}{old.id}"])
    db.add(new)
    db.flush()
    db.add(CodexFactSource(fact_id=new.id, source_batch=note.batch_id, window_sha256=digest(body), episodic_id=note.id, conversation_id=NOTES_CONVERSATION_ID,
                           window={}, quote=body, recorded_at=now, verification={"by": "user"}))
    links = (db.query(CodexFactEntity.entity_id, CodexFactEntity.role, CodexEntity.canonical_name)
             .join(CodexEntity, CodexEntity.id == CodexFactEntity.entity_id).filter(CodexFactEntity.fact_id == old.id))
    for entity_id, role, name in links.all():
        if role == "subject" or name in body.lower():         # a name the correction took out is no longer what it is about
            db.add(CodexFactEntity(fact_id=new.id, entity_id=entity_id, role=role))
    db.flush()
    store._journal(db, new, "fact_added", note.batch_id, reason="corrected_by_user")
    store.expire_fact(db, old, note.batch_id, "corrected_by_user", corrected_by=str(new.id))
    db.commit()
    return one_fact(db, str(new.id))


def remove_fact(db: Session, fact_id: str) -> dict:
    fact = _fact(db, fact_id)
    if fact.valid_until is not None:
        raise ConflictError("this fact is not in use any more")
    store.expire_fact(db, fact, uuid.uuid4(), "removed_by_user")
    db.commit()
    return _out(fact)


def put_back(db: Session, fact_id: str) -> dict:
    """Use a removed or replaced fact again. If the person had corrected it, their correction (and any correction of that) goes."""
    fact = _fact(db, fact_id)
    if fact.valid_until is None:
        raise ConflictError("this fact is already in use")
    twin = db.execute(text("SELECT 1 FROM codex_facts WHERE text_sha256 = :t AND speaker = :s AND valid_until IS NULL"),
                      {"t": fact.text_sha256, "s": fact.speaker}).first()
    if twin:
        raise ConflictError("the same fact was learned again and is already in use")
    batch, later = uuid.uuid4(), _correction(db, fact)
    while later is not None:
        if later.valid_until is None:
            store.expire_fact(db, later, batch, "correction_undone")
        later = _correction(db, later)
    store.restore_fact(db, fact.id, batch)
    db.commit()
    return _out(fact)
