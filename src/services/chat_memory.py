"""What one chat may remember, in a person's words: which memories it uses, what it leaves out, and whether other chats may use it.

The rules themselves are in scoping.py; this is what an app shows and sets.
"""
import uuid

from sqlalchemy import text
from sqlalchemy.orm import Session

from src.api.config import settings
from src.memory.chat_ids import chat_uuid
from src.memory.models import ContextCluster, Conversation, Project
from src.services import scoping
from src.services.errors import NotFoundError, ValidationError
from src.services.projects import resolve_project

# what a person chooses: how it is stored
USES = {"everything": "all", "project": "auto", "chosen": "manual", "this_chat": "chat", "private": "none"}


def uses(conv: Conversation) -> str:
    """In a person's words. The stored "auto" is the project for a chat in one, and everything for any other."""
    kept = conv.memory_scope_type
    if kept in ("auto", "project"):
        return "project" if conv.project_id else "everything" if kept == "auto" else "this_chat"
    return next(word for word, stored in USES.items() if stored == kept)


def _ids(values, what: str) -> list[uuid.UUID]:
    try:
        return list(dict.fromkeys((chat_uuid if what == "chat" else uuid.UUID)(str(v)) for v in values))
    except ValueError as exc:
        raise ValidationError(f"not a {what} id") from exc


def readable_chats(db: Session, values, me=None) -> list[uuid.UUID]:
    """Chats and documents a person named, checked: each exists, and none is private (a private chat is read only from within)."""
    ids = [i for i in _ids(values, "chat") if i != me]
    kinds = dict(db.query(Conversation.id, Conversation.memory_scope_type).filter(Conversation.id.in_(ids)).all())
    if len(kinds) < len(ids):
        raise NotFoundError("Chat not found")
    if "none" in kinds.values():
        raise ValidationError("A private chat cannot be used by another chat.")
    return ids


def topics_named(db: Session, values) -> list[uuid.UUID]:
    """Topics, or subjects inside one chat, a person chose, checked."""
    ids = _ids(values, "topic")
    if db.query(ContextCluster.id).filter(ContextCluster.id.in_(ids)).count() < len(ids):
        raise NotFoundError("Topic not found")
    return ids


def find(db: Session, chat_id: str, make: bool = False) -> Conversation:
    wanted = _ids([chat_id], "chat")[0]
    conv = db.query(Conversation).filter_by(id=wanted, kind="chat").first()
    if conv is None and make and db.get(Conversation, wanted) is None:
        conv = Conversation(id=wanted, memory_scope_type=new_chat_scope())
        db.add(conv)
        db.flush()
    if conv is None:
        raise NotFoundError("Chat not found")
    return conv


def new_chat_scope() -> str:
    """How a chat starts, until the person says otherwise. "auto" rather than "all": a new chat put in a project then uses the project."""
    return "auto" if settings.new_chats_use == "everything" else USES[settings.new_chats_use]


def get(db: Session, chat_id: str) -> dict:
    """What it may use, by name, and how many other chats that comes to now. What was deleted since is left out."""
    conv = find(db, chat_id)
    names = dict(db.query(Conversation.id, Conversation.title).filter(
        Conversation.id.in_([*(conv.included_conversation_ids or []), *(conv.excluded_conversation_ids or [])])).all())
    about = dict(db.query(ContextCluster.id, ContextCluster.name).filter(
        ContextCluster.id.in_([*(conv.cluster_ids or []), *(conv.excluded_cluster_ids or [])])).all())
    named = lambda ids, known, key: [{"id": str(i), key: known[i]} for i in ids or [] if i in known]
    project = db.get(Project, conv.project_id) if conv.project_id else None
    return dict(chat=str(conv.id), uses=uses(conv), project=dict(id=str(project.id), name=project.name) if project else None,
                chats=named(conv.included_conversation_ids, names, "title"), subjects=named(conv.cluster_ids, about, "name"),
                leave_out=dict(chats=named(conv.excluded_conversation_ids, names, "title"), subjects=named(conv.excluded_cluster_ids, about, "name")),
                used_elsewhere=conv.used_elsewhere and conv.memory_scope_type != "none", other_chats_now=_reach(db, conv))


def _reach(db: Session, conv: Conversation) -> int:
    """How many other chats with something in them it can use at this moment."""
    scope = scoping.resolve_retrieval_scope(db, conv)
    where, params = "", {"me": conv.version_of or conv.id, "out": scope.get("exclude_conversation_ids") or []}
    if scope.get("conversation_ids") is not None:
        where, params["only"] = "AND c.id = ANY(CAST(:only AS uuid[]))", scope["conversation_ids"]
    if scope.get("cluster_ids"):
        where += """ AND (c.id = ANY(CAST(:own AS uuid[])) OR EXISTS (SELECT 1 FROM episodic_memory e JOIN episodic_cluster_links l ON l.episodic_id = e.id
            WHERE e.conversation_id = c.id AND l.cluster_id = ANY(CAST(:topics AS uuid[]))))"""
        params |= {"own": scope["cluster_own"], "topics": scope["cluster_ids"]}
    if scope.get("conversation_id"):
        return 0
    return db.execute(text(f"""SELECT count(DISTINCT coalesce(c.version_of, c.id)) FROM conversations c WHERE c.kind = 'chat' AND coalesce(c.version_of, c.id) <> :me AND c.memory_scope_type <> 'none'
        AND c.id <> ALL(CAST(:out AS uuid[])) {where} AND EXISTS (SELECT 1 FROM episodic_memory e WHERE e.conversation_id = c.id)"""), params).scalar()


def choose(db: Session, chat_id: str, *, use: str | None = None, project: str | None = None, chats=None, subjects=None,
           leave_out_chats=None, leave_out_subjects=None, used_elsewhere: bool | None = None) -> dict:
    """Only what is given changes. A chat that does not exist yet is made, so the choice can come before the first message."""
    conv = find(db, chat_id, make=True)
    if use is not None and use not in USES:
        raise ValidationError(f"uses is one of: {', '.join(USES)}")
    if project is None:
        place = conv.project_id
    else:
        place = resolve_project(db, project).id if project else None
    if use is None:
        use = uses(conv)
        if project is not None and use in ("everything", "project"):
            use = "project" if place else "everything"
    if use == "project" and place is None:
        raise ValidationError("This chat is in no project. Say which one it belongs to.")
    if use == "private" and project:
        raise ValidationError("A private chat cannot be in a project.")
    picked = [str(i) for i in readable_chats(db, chats, conv.id)] if chats is not None else None
    kept = {"everything": "all" if place else "auto"}.get(use, USES[use])
    scoping.set_scope(db, str(conv.id), kept, project="" if use == "private" or (project is not None and not place) else str(place) if project else None,
                      included_conversation_ids=picked,
                      cluster_ids=None if subjects is None else topics_named(db, subjects),
                      excluded_conversation_ids=None if leave_out_chats is None else [i for i in _ids(leave_out_chats, "chat") if i != conv.id],
                      excluded_cluster_ids=None if leave_out_subjects is None else topics_named(db, leave_out_subjects))
    if used_elsewhere is not None:
        conv.used_elsewhere = used_elsewhere
        scoping.branches_alike(db, conv)
        db.commit()
    return get(db, chat_id)
