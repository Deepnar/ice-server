"""Topics: what a person's chats have been about, across all of them, to choose memory from.

ICE sorts what is said into topics by itself (src/workers/topics.py). It never limits a search to one on its own: only the person's choice does
(chat_memory.choose, or `topics` with one message). The person names, joins, splits, removes and corrects, and that holds:

- a joined topic stays as it is and points to the one it joined, so parting them again gives back exactly what each held;
- a removed topic is only hidden, and ICE does not make it again;
- an exchange the person took out is not put back, and one they put in stays.

An exchange can be in several topics. Kept in the same tables as the subjects inside one chat (`context_clusters`, `topic` set), so every search holds
to them the same way, for old exchanges in cold storage too.
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy import text
from sqlalchemy.dialects.postgresql import UUID, array, insert
from sqlalchemy.orm import Session

from src.memory import branches
from src.memory.chat_ids import chat_uuid
from src.memory.models import ContextCluster, Conversation, TopicPart, TopicSays
from src.memory.source import source_units
from src.services.errors import NotFoundError, ValidationError

# Said to the encoder before the words of a subject, so that it compares areas and not wording.
SAME_AREA = "Instruct: Find what belongs to the same area of a person's life or interests\nQuery: "

# Every exchange with a topic it is in, wherever it is stored now. A private chat is in none.
MEMBERS = """
    SELECT l.cluster_id AS topic, e.id, e.conversation_id, e.timestamp FROM episodic_cluster_links l
      JOIN episodic_memory e ON e.id = l.episodic_id WHERE NOT e.is_private AND l.cluster_id = ANY(CAST(:topics AS uuid[]))
    UNION ALL
    SELECT k.topic, c.id, c.conversation_id, c.timestamp FROM cold_storage c CROSS JOIN LATERAL unnest(c.cluster_ids) AS k(topic)
      WHERE NOT c.is_private AND c.cluster_ids && CAST(:topics AS uuid[]) AND k.topic = ANY(CAST(:topics AS uuid[]))
        AND NOT EXISTS (SELECT 1 FROM episodic_memory e WHERE e.id = c.id)"""


def _ids(values, what: str = "topic") -> list[uuid.UUID]:
    try:
        return list(dict.fromkeys((chat_uuid if what == "chat" else uuid.UUID)(str(v)) for v in values))
    except ValueError as exc:
        raise ValidationError(f"not a {what} id") from exc


def tops(db: Session) -> dict:
    """{topic: the one it was joined into, at the end of the line, or itself}."""
    into = dict(db.query(ContextCluster.id, ContextCluster.joined_into).filter(ContextCluster.topic).all())
    out = {}
    for topic in into:
        at, been = topic, set()
        while into.get(at) and at not in been:
            been.add(at)
            at = into[at]
        out[topic] = at
    return out


def family(db: Session, ids) -> list[str]:
    """These, and every topic joined with them: what a choice of them stands for. A subject inside one chat stands for itself."""
    ids = [uuid.UUID(str(i)) for i in ids or []]
    if not ids:
        return []
    top = tops(db)
    chosen = {top.get(i, i) for i in ids}
    return sorted(str(i) for i in {*ids, *(t for t, at in top.items() if at in chosen)})


def _get(db: Session, topic_id, removed: bool = False) -> ContextCluster:
    row = db.query(ContextCluster).filter_by(id=_ids([topic_id])[0], topic=True).first()
    if row is None or (row.removed_at is not None and not removed):
        raise NotFoundError("Topic not found")
    return row


def _said(db: Session, messages=None, chats=None) -> list[uuid.UUID]:
    """The exchanges a person means: named one by one, or a whole chat in every version of it."""
    wanted, convs = _ids(messages or [], "message"), _ids(chats or [], "chat")
    params = {"ids": [str(i) for i in wanted], "convs": [str(i) for i in branches.versions(db, convs)]}
    found = db.execute(text(" UNION ".join(f"""SELECT m.id, m.is_private, m.conversation_id FROM {table} m
        WHERE m.id = ANY(CAST(:ids AS uuid[])) OR m.conversation_id = ANY(CAST(:convs AS uuid[]))""" for table in ("episodic_memory", "cold_storage"))), params).all()
    if any(r.is_private for r in found):
        raise ValidationError("A private chat is in no topic.")
    if set(wanted) - {r.id for r in found}:
        raise NotFoundError("Message not found")
    known = {i for (i,) in db.query(Conversation.id).filter(Conversation.id.in_(convs))}
    if set(convs) - known:
        raise NotFoundError("Chat not found")
    return list({r.id for r in found})


def put(db: Session, topic_id, exchanges) -> None:
    """Into this topic, wherever each exchange is stored. The caller commits."""
    params = {"topic": topic_id, "ids": [str(i) for i in exchanges]}
    db.execute(text("""INSERT INTO episodic_cluster_links (episodic_id, cluster_id) SELECT id, :topic FROM episodic_memory
        WHERE id = ANY(CAST(:ids AS uuid[])) ON CONFLICT DO NOTHING"""), params)
    db.execute(text("""UPDATE cold_storage SET cluster_ids = array_append(coalesce(cluster_ids, '{}'), CAST(:topic AS uuid))
        WHERE id = ANY(CAST(:ids AS uuid[])) AND NOT coalesce(CAST(:topic AS uuid) = ANY(cluster_ids), false)"""), params)


def _take(db: Session, topics, exchanges) -> None:
    params = {"topics": [str(t) for t in topics], "ids": [str(i) for i in exchanges]}
    db.execute(text("DELETE FROM episodic_cluster_links WHERE episodic_id = ANY(CAST(:ids AS uuid[])) AND cluster_id = ANY(CAST(:topics AS uuid[]))"), params)
    db.execute(text("""UPDATE cold_storage SET cluster_ids = ARRAY(SELECT x FROM unnest(cluster_ids) x WHERE x <> ALL(CAST(:topics AS uuid[])))
        WHERE id = ANY(CAST(:ids AS uuid[])) AND cluster_ids && CAST(:topics AS uuid[])"""), params)


def meaning(words: str) -> list[float]:
    from src.memory.embedder import get_embedder
    return get_embedder().encode(SAME_AREA + words, convert_to_tensor=False).tolist()


def teach(db: Session, topic_id, exchanges) -> None:
    """What these exchanges were about is part of this topic now, so what is like them comes here too. The caller commits."""
    if not exchanges:
        return
    here = {(p.conversation_id, p.subject) for p in db.query(TopicPart).filter_by(topic_id=topic_id)}
    for part in db.query(TopicPart).filter(TopicPart.exchanges.op("&&")(array(list(exchanges), type_=UUID(as_uuid=True)))).all():
        if (part.conversation_id, part.subject) not in here:
            here.add((part.conversation_id, part.subject))
            db.add(TopicPart(topic_id=topic_id, conversation_id=part.conversation_id, subject=part.subject, about=part.about,
                             exchanges=[i for i in part.exchanges if i in set(exchanges)], embedding=part.embedding))


def _unteach(db: Session, topics, exchanges) -> None:
    gone = set(exchanges)
    for part in db.query(TopicPart).filter(TopicPart.topic_id.in_([uuid.UUID(str(t)) for t in topics])).all():
        if left := [i for i in part.exchanges if i not in gone]:
            part.exchanges = left
        elif part.exchanges:
            db.delete(part)


def _say(db: Session, topic_id, exchanges, belongs: bool) -> None:
    now = datetime.now(timezone.utc)
    rows = [dict(exchange_id=i, topic_id=topic_id, belongs=belongs, at=now) for i in exchanges]
    if rows:
        db.execute(insert(TopicSays).on_conflict_do_update(index_elements=["exchange_id", "topic_id"], set_=dict(belongs=belongs, at=now)), rows)


def taken_out(db: Session, exchanges) -> set:
    """(exchange, topic) the person said do not go together."""
    top = tops(db)
    return {(e, top.get(t, t)) for e, t in db.query(TopicSays.exchange_id, TopicSays.topic_id).filter(TopicSays.exchange_id.in_(list(exchanges)), ~TopicSays.belongs)}


# ── what an app shows ──────────────────────────────────────────────────────

def _held(db: Session, ids) -> tuple[dict, dict]:
    """{topic: {exchange: its row}} under the topic it was joined into, and that map. A version of a chat that is not in use does not count."""
    top = tops(db)
    wanted = {top.get(i, i) for i in ids}
    hidden = set(branches.unheard(db).messages)
    out = {i: {} for i in wanted}
    members = [t for t, at in top.items() if at in wanted]
    for r in db.execute(text(MEMBERS), {"topics": [str(t) for t in members]}):
        if str(r.id) not in hidden:
            out[top[r.topic]][r.id] = r
    return out, top


def _about(db: Session, top: dict) -> dict:
    """{topic: the subjects in it, oldest first}."""
    out = {}
    for topic, subject in db.query(TopicPart.topic_id, TopicPart.subject).filter(TopicPart.conversation_id.isnot(None)).order_by(TopicPart.at):
        out.setdefault(top[topic], []).append(subject)
    return out


def _shown(row: ContextCluster, held: dict, joined: list, about=()) -> dict:
    """*about*: the subjects in it, when nobody described it."""
    times = [r.timestamp for r in held.values() if r.timestamp]
    return dict(id=str(row.id), name=row.name, about=row.description or "; ".join(list(dict.fromkeys(about))[-8:]), exchanges=len(held), chats=len({r.conversation_id for r in held.values()}),
                last_message_at=max(times).isoformat() if times else None, named_by_you=row.named_by_person,
                joined=[dict(id=str(j.id), name=j.name) for j in joined], **({"removed": True} if row.removed_at else {}))


def listed(db: Session, search: str = "", chat_id: str = "", removed: bool = False, limit: int = 50, offset: int = 0) -> dict:
    """The topics, the ones in most chats first; with *chat_id* only those of that chat. `waiting`: exchanges ICE has not sorted yet."""
    rows = {r.id: r for r in db.query(ContextCluster).filter(ContextCluster.topic).all()}
    held, top = _held(db, [i for i in rows])
    if chat_id:
        convs = set(branches.versions(db, _ids([chat_id], "chat")))
        convs |= {uuid.UUID(i) for i in branches.with_beginnings(db, _ids([chat_id], "chat"))}
    about, out = _about(db, top), []
    for topic, inside in held.items():
        row, joined = rows[topic], [rows[t] for t, at in top.items() if at == topic and t != topic]
        words = " ".join([row.name, row.description or "", *about.get(topic, []), *(row.called_before or []), *(j.name for j in joined)]).casefold()
        if bool(row.removed_at) != removed or any(w not in words for w in search.casefold().split()):
            continue
        if not inside and not row.named_by_person:                   # only what was said in a version of a chat that is not in use
            continue
        if chat_id and not any(r.conversation_id in convs for r in inside.values()):
            continue
        out.append(_shown(row, inside, joined, about.get(topic, [])))
    out.sort(key=lambda t: (-t["chats"], -t["exchanges"], t["name"].casefold()))
    start = max(0, offset)
    return dict(total=len(out), waiting=waiting(db), topics=out[start:start + max(1, min(limit, 200))])


def waiting(db: Session) -> int:
    return db.execute(text(f"SELECT count(*) FROM ({UNREAD}) u")).scalar()


# Said in a chat (not a document, not a private one) and not sorted yet.
UNREAD = " UNION ".join(f"""SELECT m.id, m.conversation_id, m.timestamp FROM {table} m JOIN conversations c ON c.id = m.conversation_id
    WHERE c.kind = 'chat' AND c.memory_scope_type <> 'none' AND NOT m.is_private AND NOT EXISTS (SELECT 1 FROM topic_read r WHERE r.exchange_id = m.id)"""
                        for table in ("episodic_memory", "cold_storage"))


def one(db: Session, topic_id: str, limit: int = 50, offset: int = 0) -> dict:
    """A topic and what is in it, newest first."""
    row = _get(db, topic_id, removed=True)
    held, top = _held(db, [row.id])
    at = top[row.id]
    if at != row.id:
        row = db.get(ContextCluster, at)
    inside = sorted(held[at].values(), key=lambda r: (r.timestamp is not None, r.timestamp, str(r.id)), reverse=True)
    start = max(0, offset)
    page = inside[start:start + max(1, min(limit, 200))]
    titles = dict(db.query(Conversation.id, Conversation.title).filter(Conversation.id.in_({r.conversation_id for r in page})).all())
    said = {r.id: " ".join(u.text for u in source_units(r) if u.role in ("user", "unknown")) for r in db.execute(text(" UNION ALL ".join(
        f"SELECT id, raw_text, source_spans FROM {table} WHERE id = ANY(CAST(:ids AS uuid[]))" for table in ("episodic_memory", "cold_storage"))), {"ids": [str(r.id) for r in page]})}
    joined = db.query(ContextCluster).filter(ContextCluster.id.in_([t for t, a in top.items() if a == at and t != at])).all()
    return dict(**_shown(row, held[at], joined, _about(db, top).get(at, [])), messages=[dict(id=str(r.id), said=said.get(r.id, ""), at=r.timestamp.isoformat() if r.timestamp else None,
                                                               chat=dict(id=str(r.conversation_id), title=titles.get(r.conversation_id))) for r in page])


# ── what a person does ─────────────────────────────────────────────────────

def _name(value: str) -> str:
    name = " ".join((value or "").split())
    if not name or len(name) > 80:
        raise ValidationError("A topic needs a name of at most 80 characters.")
    return name


def _free(db: Session, name: str, but=None) -> None:
    same = db.query(ContextCluster.id).filter(ContextCluster.topic, ContextCluster.removed_at.is_(None), ContextCluster.joined_into.is_(None))
    if any(row.id != but and row.name.casefold() == name.casefold() for row in same.add_columns(ContextCluster.name)):
        raise ValidationError(f"There is already a topic called {name}.")


def make(db: Session, name: str, about: str = "", messages=None, chats=None) -> dict:
    name = _name(name)
    _free(db, name)
    inside = _said(db, messages, chats)
    row = ContextCluster(name=name, description=" ".join(about.split()), topic=True, named_by_person=True)
    db.add(row)
    db.flush()
    db.add(TopicPart(topic_id=row.id, subject=name, about=row.description, embedding=meaning(f"{name}: {row.description}" if row.description else name)))
    put(db, row.id, inside)
    teach(db, row.id, inside)
    _say(db, row.id, inside, True)
    db.commit()
    return one(db, str(row.id))


def change(db: Session, topic_id: str, name: str | None = None, about: str | None = None) -> dict:
    row = _get(db, topic_id)
    if name is not None and _name(name) != row.name:
        name = _name(name)
        _free(db, name, but=row.id)
        row.called_before = list(dict.fromkeys([*(row.called_before or []), row.name]))
        row.name, row.named_by_person = name, True
    if about is not None:
        row.description, row.named_by_person = " ".join(about.split()), True
    row.updated_at = datetime.now(timezone.utc)
    db.commit()
    return one(db, topic_id)


def join(db: Session, topic_id: str, others) -> dict:
    """The others become part of this one."""
    row, top = _get(db, topic_id), tops(db)
    if top[row.id] != row.id:
        raise ValidationError("This topic is itself part of another one.")
    for other in _ids(others):
        other = _get(db, other)
        if top[other.id] == row.id:
            continue
        if other.joined_into is not None:
            raise ValidationError(f"{other.name} is already part of another topic.")
        other.joined_into = row.id
    db.commit()
    return one(db, topic_id)


def part(db: Session, topic_id: str) -> dict:
    """No longer part of the one it was joined into."""
    row = _get(db, topic_id)
    if row.joined_into is None:
        raise ValidationError("This topic is not part of another one.")
    row.joined_into, row.named_by_person = None, True          # ICE does not join them again
    db.commit()
    return one(db, topic_id)


def put_in(db: Session, topic_id: str, messages=None, chats=None) -> dict:
    row, inside = _get(db, topic_id), _said(db, messages, chats)
    at = tops(db)[row.id]
    put(db, at, inside)
    teach(db, at, inside)
    _unsay(db, at, inside)
    _say(db, at, inside, True)
    db.commit()
    return one(db, topic_id)


def _unsay(db: Session, top_id, exchanges) -> None:
    parts = [uuid.UUID(i) for i in family(db, [top_id])]
    db.query(TopicSays).filter(TopicSays.exchange_id.in_(exchanges), TopicSays.topic_id.in_(parts)).delete(synchronize_session=False)


def take_out(db: Session, topic_id: str, messages=None, chats=None) -> dict:
    row, inside = _get(db, topic_id), _said(db, messages, chats)
    at = tops(db)[row.id]
    parts = family(db, [at])
    _take(db, parts, inside)
    _unteach(db, parts, inside)
    _unsay(db, at, inside)
    _say(db, at, inside, False)
    db.commit()
    return one(db, topic_id)


def split(db: Session, topic_id: str, name: str, messages=None, chats=None) -> dict:
    """These leave the topic and make one of their own."""
    row = _get(db, topic_id)
    held, top = _held(db, [row.id])
    inside = [str(i) for i in _said(db, messages, chats) if i in held[top[row.id]]]
    if not inside:
        raise ValidationError("None of these is in the topic.")
    new = make(db, name, messages=inside)
    take_out(db, topic_id, messages=inside)
    return new


def remove(db: Session, topic_id: str) -> dict:
    """Hidden, and not made again. What was said stays; a chat that uses this topic goes on doing so until its person chooses otherwise."""
    row = _get(db, topic_id)
    row.removed_at = datetime.now(timezone.utc)
    db.commit()
    return dict(id=str(row.id), removed=True)


def bring_back(db: Session, topic_id: str) -> dict:
    row = _get(db, topic_id, removed=True)
    if row.joined_into is None:
        _free(db, row.name, but=row.id)
    row.removed_at = None
    db.commit()
    return one(db, topic_id)


def forget(db: Session, exchanges) -> None:
    """Deleted messages leave nothing here. The caller commits."""
    for table in ("topic_read", "topic_says"):
        db.execute(text(f"DELETE FROM {table} WHERE exchange_id = ANY(CAST(:ids AS uuid[]))"), {"ids": [str(i) for i in exchanges]})
