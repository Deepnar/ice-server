"""The people, places and things in what ICE believes, as an app shows and corrects them: a list, a page, a picture; name, note, merge, split.

Only what came out of conversations and documents. The map of a project's code lives in the same table and has its own service (graph.py).
"""
import uuid
from datetime import datetime, timezone

import structlog
from sqlalchemy import text
from sqlalchemy.orm import Session

from src.memory import facts as store
from src.memory.models import CodexEntity, CodexEvent, ReviewQueue
from src.retrieval.evolution import log_description_update
from src.services import facts as facts_service
from src.services import review
from src.services.errors import ConflictError, NotFoundError, ValidationError

logger = structlog.get_logger("ice.services.entities")

BY_HAND = "you"
MOST_DRAWN = 200
LIVE = "e.source = 'conversation' AND NOT (e.properties ? 'merged_into') AND NOT (e.properties ? 'deleted_reason')"
# current facts a message still backs: the only ones an app may show
SHOWN = """shown AS (SELECT f.id, f.relation FROM codex_facts f WHERE f.valid_until IS NULL
           AND EXISTS (SELECT 1 FROM codex_fact_sources s WHERE s.fact_id = f.id))"""


def _find(db: Session, entity_id: str, lock: bool = False) -> CodexEntity:
    """The entity, or the one it was merged into. One whose messages were deleted, and a piece of code, are not found."""
    try:
        wanted = uuid.UUID(str(entity_id))
    except ValueError as exc:
        raise ValidationError("not an entity id") from exc
    seen = set()
    while wanted not in seen:
        seen.add(wanted)
        query = db.query(CodexEntity).filter_by(id=wanted, source="conversation")
        entity = (query.populate_existing().with_for_update() if lock else query).first()
        if entity is None or "deleted_reason" in (entity.properties or {}):
            break
        into = (entity.properties or {}).get("merged_into")
        if not into:
            return entity
        wanted = uuid.UUID(into)
    raise NotFoundError("Entity not found")


def _name(canonical: str, aliases) -> str:
    """As it was written ("Biscuit"), not as it is stored ("biscuit")."""
    return next((a for a in aliases or [] if store.canonical(a) == canonical), canonical)


def _kind(canonical: str) -> str:
    return {"user": "you", "assistant": "assistant"}.get(canonical, "thing")


def _node(row, facts: int) -> dict:
    return dict(id=str(row.id), name=_name(row.canonical_name, row.aliases), kind=_kind(row.canonical_name), facts=facts)


def list_entities(db: Session, search: str = "", limit: int = 50, offset: int = 0) -> dict:
    """Most facts first. *search* keeps those with all these words, half-typed ones too, in a name they go by."""
    params, where = {"limit": max(1, min(limit, 200)), "offset": max(0, offset)}, LIVE
    for n, word in enumerate(search.split()):
        where += f" AND strpos(lower(e.canonical_name || ' ' || array_to_string(e.aliases, ' ')), :w{n}) > 0"
        params[f"w{n}"] = word.lower()
    rows = db.execute(text(f"""
        WITH {SHOWN}, counts AS (SELECT fe.entity_id, count(DISTINCT fe.fact_id) AS n FROM codex_fact_entities fe JOIN shown ON shown.id = fe.fact_id GROUP BY 1)
        SELECT e.id, e.canonical_name, e.aliases, coalesce(c.n, 0) AS n, count(*) OVER () AS total
        FROM codex_entities e LEFT JOIN counts c ON c.entity_id = e.id WHERE {where}
        ORDER BY n DESC, e.canonical_name LIMIT :limit OFFSET :offset"""), params).all()
    total = rows[0].total if rows else 0
    if not rows and params["offset"]:
        total = list_entities(db, search, 1, 0)["total"]
    return dict(total=total, entities=[_node(r, r.n) for r in rows])


def _neighbours(db: Session, entity_id, limit: int) -> list:
    return db.execute(text(f"""
        WITH {SHOWN}
        SELECT o.entity_id AS id, count(DISTINCT o.fact_id) AS shared FROM codex_fact_entities m
        JOIN shown ON shown.id = m.fact_id JOIN codex_fact_entities o ON o.fact_id = m.fact_id AND o.entity_id <> m.entity_id
        JOIN codex_entities e ON e.id = o.entity_id AND {LIVE}
        WHERE m.entity_id = :id GROUP BY 1 ORDER BY 2 DESC, 1 LIMIT :limit"""), {"id": entity_id, "limit": limit}).all()


def picture(db: Session, around: str = "", limit: int = 60) -> dict:
    """What an app draws: things, and a line between two that share a fact. The most talked about, or one and what is nearest to it."""
    limit = max(2, min(limit, MOST_DRAWN))
    if around:
        middle = _find(db, around).id
        ids = [middle] + [r.id for r in _neighbours(db, middle, limit - 1)]
    else:
        ids = [uuid.UUID(e["id"]) for e in list_entities(db, limit=limit)["entities"] if e["facts"]]
    nodes = db.execute(text(f"""
        WITH {SHOWN} SELECT e.id, e.canonical_name, e.aliases, count(DISTINCT shown.id) AS n FROM codex_entities e
        LEFT JOIN codex_fact_entities fe ON fe.entity_id = e.id LEFT JOIN shown ON shown.id = fe.fact_id
        WHERE e.id = ANY(:ids) GROUP BY e.id ORDER BY n DESC, e.canonical_name"""), {"ids": ids}).all()
    lines = db.execute(text(f"""
        WITH {SHOWN}, held AS (SELECT DISTINCT fe.fact_id, fe.entity_id FROM codex_fact_entities fe JOIN shown ON shown.id = fe.fact_id WHERE fe.entity_id = ANY(:ids))
        SELECT a.entity_id AS a, b.entity_id AS b, count(*) AS n FROM held a JOIN held b ON a.fact_id = b.fact_id AND a.entity_id < b.entity_id
        GROUP BY 1, 2 ORDER BY 3 DESC, 1, 2"""), {"ids": ids}).all()
    said = {}
    for r in db.execute(text(f"""
        WITH {SHOWN} SELECT s.entity_id AS subject, o.entity_id AS object, shown.relation, count(*) AS n FROM codex_fact_entities s
        JOIN codex_fact_entities o ON o.fact_id = s.fact_id AND o.role = 'object' AND o.entity_id <> s.entity_id JOIN shown ON shown.id = s.fact_id
        WHERE s.role = 'subject' AND s.entity_id = ANY(:ids) AND o.entity_id = ANY(:ids) AND shown.relation <> ''
        GROUP BY 1, 2, 3 ORDER BY 4 DESC, 3"""), {"ids": ids}):
        said.setdefault(frozenset((r.subject, r.object)), []).append(dict(subject=str(r.subject), words=r.relation))
    return dict(nodes=[_node(r, r.n) for r in nodes],
                links=[dict(a=str(r.a), b=str(r.b), facts=r.n, says=said.get(frozenset((r.a, r.b)), [])[:3]) for r in lines])


def one_entity(db: Session, entity_id: str) -> dict:
    """Its page: names, the person's note, facts now and before, what it is seen with, and what was merged into it."""
    entity = _find(db, entity_id)
    name = _name(entity.canonical_name, entity.aliases)
    near = {r.id: r.shared for r in _neighbours(db, entity.id, 20)}
    rows = {r.id: r for r in db.query(CodexEntity.id, CodexEntity.canonical_name, CodexEntity.aliases).filter(CodexEntity.id.in_(near))}
    now = facts_service.list_facts(db, entity_id=str(entity.id), limit=30)
    merged = []
    for event in db.query(CodexEvent).filter_by(entity_id=entity.id, event_type="entity_merged").order_by(CodexEvent.timestamp.desc()):
        other = db.get(CodexEntity, uuid.UUID(event.payload["absorbed_id"]))
        if "undo" in event.payload and other is not None and (other.properties or {}).get("merged_into") == str(entity.id):
            before = event.payload["undo"]["absorb_before"]
            merged.append(dict(merge=str(event.id), name=_name(before["canonical_name"], before["aliases"]), at=event.timestamp.isoformat(),
                               by=BY_HAND if event.payload.get("agent_run_id") == BY_HAND else "ice"))
    return dict(id=str(entity.id), name=name, kind=_kind(entity.canonical_name), note=entity.description or "",
                also_called=[a for a in dict.fromkeys(entity.aliases or []) if store.canonical(a) != entity.canonical_name],
                facts_total=now["total"], facts=now["facts"], replaced=facts_service.list_facts(db, entity_id=str(entity.id), state="replaced", limit=10)["facts"],
                seen_with=[dict(id=str(i), name=_name(rows[i].canonical_name, rows[i].aliases), kind=_kind(rows[i].canonical_name), facts=n) for i, n in near.items()],
                merged=merged)


def change_entity(db: Session, entity_id: str, embedder, *, name: str | None = None, note: str | None = None) -> dict:
    """A new name (the old one still leads here) or the person's own note."""
    entity = _find(db, entity_id, lock=True)
    if name is not None:
        _rename(db, entity, " ".join(name.split()), embedder)
    if note is not None and note != (entity.description or ""):
        old, entity.description = entity.description, note
        log_description_update(db, entity, old, note, source=BY_HAND)
    entity.last_updated = datetime.now(timezone.utc)
    db.commit()
    return one_entity(db, entity_id)


def _rename(db: Session, entity: CodexEntity, name: str, embedder) -> None:
    from src.workers.maintenance_agent import merge_key  # lazy: it loads the background client
    old, new = entity.canonical_name, store.canonical(name)
    if old in store.PARTIES:
        raise ValidationError("You and the assistant keep their names. To say that a name is you, merge that name into you.")
    if new in store.PARTIES or not store.linkable(name):
        raise ValidationError("A name is a few words, with letters in it.")
    if new != old:
        other = db.execute(text(f"""SELECT e.id, e.canonical_name, e.aliases FROM codex_entities e WHERE {LIVE} AND e.id <> :id
            AND (e.canonical_name = :new OR EXISTS (SELECT 1 FROM unnest(e.aliases) a WHERE lower(a) = :new)) LIMIT 1"""), {"id": entity.id, "new": new}).first()
        if other is not None:
            raise ConflictError(f"{_name(other.canonical_name, other.aliases)} already goes by that name; merge the two instead (id {other.id})")
        entity.canonical_name = new
        entity.properties = {**(entity.properties or {}), "merge_key": merge_key(new)}
        entity.embedding = embedder.encode(new, convert_to_tensor=False).tolist()
        db.add(CodexEvent(entity_id=entity.id, event_type="entity_renamed", payload={"old": old, "new": new, "source": BY_HAND}, batch_source=uuid.uuid4()))
    entity.aliases = list(dict.fromkeys([name, *(entity.aliases or []), old]))


def merge(db: Session, entity_id: str, into: str) -> dict:
    """They are one: *entity_id* becomes a name of *into*, with its facts. Undone by `split`."""
    from src.workers.codex_ops import merge_entities
    from src.workers.maintenance_agent import _pair_key
    for one in sorted((str(entity_id), str(into))):         # always the same order, so two merges cannot wait on each other
        _find(db, one, lock=True)
    gone, keep = _find(db, entity_id), _find(db, into)
    if gone.id == keep.id:
        raise ValidationError("They are already one.")
    if gone.canonical_name in store.PARTIES:
        raise ValidationError("You and the assistant can only be what something is merged into.")
    ids, names = (keep.id, gone.id), (keep.canonical_name, gone.canonical_name)
    done = merge_entities(db, *ids, agent_run_id=BY_HAND)
    if done["status"] != "merged":
        raise ConflictError(f"not merged: {done['reason']}")
    db.add(ReviewQueue(item_type="entity_merge", status="applied", item_content=dict(
        keep_id=str(ids[0]), absorb_id=str(ids[1]), keep_name=names[0], absorb_name=names[1], pair_key=_pair_key(*ids),
        merge_event_id=done["merge_event_id"], proposed_by=BY_HAND)))
    db.commit()
    return one_entity(db, str(ids[0]))


def split(db: Session, entity_id: str, merge_id: str) -> dict:
    """Undo one merge, whoever made it. ICE does not put the two together again by itself."""
    from src.workers.codex_ops import unmerge_entities
    from src.workers.maintenance_agent import _pair_key
    entity = _find(db, entity_id, lock=True)
    try:
        event = db.get(CodexEvent, uuid.UUID(str(merge_id)))
    except ValueError as exc:
        raise ValidationError("not a merge id") from exc
    if event is None or event.event_type != "entity_merged" or event.entity_id != entity.id:
        raise NotFoundError("No such merge on this entity")
    keep_id, gone_id = entity.id, uuid.UUID(event.payload["absorbed_id"])
    noted = db.query(ReviewQueue).filter(ReviewQueue.item_type == "entity_merge", ReviewQueue.status == "applied",
                                         ReviewQueue.item_content["merge_event_id"].astext == str(merge_id)).first()
    if noted is not None:
        review.undo(db, str(noted.id))
    else:                                                   # merged by ICE without a note: same name, written differently
        done = unmerge_entities(db, merge_id, agent_run_id=BY_HAND)
        if done["status"] != "unmerged":
            raise ConflictError(f"this merge cannot be undone: {done['reason']}")
        db.add(ReviewQueue(item_type="entity_merge", status="undone", item_content=dict(
            keep_id=str(keep_id), absorb_id=str(gone_id), pair_key=_pair_key(keep_id, gone_id), merge_event_id=str(merge_id), proposed_by="ice")))
        db.commit()
    return dict(entity=one_entity(db, str(keep_id)), split_off=one_entity(db, str(gone_id)))
