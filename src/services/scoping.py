"""Conversation-scoping + classification-curation service (E0).

Covers the router's C4 (conversation scope, incl. the G16 privacy re-sync)
and C3 (manual label correction — user curation of a batch's classification,
grouped here as the second "user control over what memory sees" surface).
"""
import uuid
from datetime import datetime, timezone
from typing import List, Optional

from sqlalchemy import text as sql_text
from sqlalchemy.orm import Session

from src.memory import branches
from src.memory.models import (
    Conversation,
    CuratedLabel,
    Document,
    DocumentLink,
    EpisodicMemory,
)
from src.services.errors import NotFoundError, ValidationError
from src.services.topics import family

#: C6: the scope vocabulary is CLOSED. `set_scope` used to accept any string
#: and store it verbatim, and main.py only branched on 'none'/'project' — so a
#: typo'd or invented mode was silently retrieved as 'auto'. Rejecting is the
#: only honest option: a scope that quietly means something else is a privacy
#: surface, not a convenience.
VALID_SCOPE_TYPES = ("none", "auto", "project", "manual", "chat", "all")


def resolve_project_pull_scope(db: Session, project_ref: str) -> dict:
    """Explicit MCP project choice, closed over eligible chats and their docs.

    The empty conversation list is intentional: a registered project with no
    memory may still expose its code graph, but must not search global turns.
    """
    from src.services.projects import resolve_project

    project = resolve_project(db, project_ref)
    chat_ids = [row.id for row in db.query(Conversation.id).filter(
        Conversation.project_id == project.id,
        Conversation.kind == "chat",
        Conversation.memory_scope_type != "none",
        Conversation.used_elsewhere.is_(True),
    ).all()]
    document_ids = [row.conversation_id for row in db.query(
        Document.conversation_id,
    ).join(DocumentLink, DocumentLink.document_id == Document.id).join(
        Conversation, Conversation.id == Document.conversation_id,
    ).filter(
        DocumentLink.conversation_id.in_(chat_ids),
        DocumentLink.enabled.is_(True),
        Conversation.memory_scope_type != "none",
    ).distinct().all()]
    return {
        "project_id": str(project.id),
        "conversation_ids": sorted({str(cid) for cid in chat_ids + document_ids}),
    }


def kept_apart(db: Session, conv: Optional[Conversation] = None) -> set[str]:
    """What nobody outside may use: chats their person keeps to themselves, and the chats of projects kept apart.
    *conv* sees itself, and the rest of its own project."""
    mine = {"me": conv.id if conv else None, "project": conv.project_id if conv else None}
    own = {*branches.with_beginnings(db, [conv.id]), *map(str, branches.versions(db, [conv.id]))} if conv else set()
    return {str(r.id) for r in db.execute(sql_text("""
        SELECT c.id FROM conversations c LEFT JOIN projects p ON p.id = c.project_id
        WHERE c.id IS DISTINCT FROM CAST(:me AS uuid) AND (NOT c.used_elsewhere
              OR (p.settings->>'kept_apart' = 'true' AND p.id IS DISTINCT FROM CAST(:project AS uuid)))"""), mine)} - own


def _uuid_list(values: Optional[List[str]]) -> Optional[List[uuid.UUID]]:
    """None = leave the column unchanged; [] = clear it. Every id-set
    parameter below shares these semantics (`cluster_ids` included, as of C6 —
    it used to wipe on None, which is why /scope had to re-send the current
    value on every call just to avoid destroying it)."""
    if values is None:
        return None
    return [v if isinstance(v, uuid.UUID) else uuid.UUID(str(v)) for v in values]


def set_scope(db: Session, conv_id: str, memory_scope_type: str,
              cluster_ids: Optional[List[str]] = None,
              project: Optional[str] = None,
              included_conversation_ids: Optional[List[str]] = None,
              excluded_conversation_ids: Optional[List[str]] = None,
              excluded_cluster_ids: Optional[List[str]] = None) -> dict:
    """*project* (E1 D11): slug/name/id attaches the conversation to a
    project (coding scope); empty string detaches; None leaves it unchanged.
    Incognito ('none') conversations refuse attachment — private turns must
    never feed a project's shared context.

    C6 id sets — all `None` = unchanged, `[]` = clear:
      *included_conversation_ids* — the cross-chat set a 'manual' conversation
        reads besides itself (ignored in other modes; kept, not wiped, so
        flipping auto→manual→auto doesn't destroy the pick).
      *excluded_conversation_ids* / *excluded_cluster_ids* — never retrieve
        these, in EVERY mode. The middle ground between adding to scope and
        deleting: keep the memory, stop reading it.
    """
    if memory_scope_type not in VALID_SCOPE_TYPES:
        raise ValidationError(
            f"unknown memory_scope_type {memory_scope_type!r} — "
            f"valid: {', '.join(VALID_SCOPE_TYPES)}")
    conv = db.query(Conversation).filter_by(id=uuid.UUID(conv_id)).first()
    if not conv:
        raise NotFoundError("Conversation not found")
    was_private = conv.memory_scope_type == "none"
    conv.memory_scope_type = memory_scope_type
    for attr, value in (
        ("cluster_ids", cluster_ids),
        ("included_conversation_ids", included_conversation_ids),
        ("excluded_conversation_ids", excluded_conversation_ids),
        ("excluded_cluster_ids", excluded_cluster_ids),
    ):
        parsed = _uuid_list(value)
        if parsed is not None:
            setattr(conv, attr, parsed)
    if project is not None:
        if project == "":
            conv.project_id = None
        else:
            from src.services.projects import resolve_project
            if memory_scope_type == "none":
                raise ValidationError(
                    "an incognito ('none') conversation cannot attach to a project")
            conv.project_id = resolve_project(db, project).id
    branches_alike(db, conv)
    # G16: privacy is denormalised onto episodic rows for the retrieval-time
    # visibility invariant — keep it in sync when the scope crosses the
    # none-boundary in either direction.
    now_private = memory_scope_type == "none"
    if was_private != now_private:
        db.query(EpisodicMemory).filter(EpisodicMemory.conversation_id.in_(branches.versions(db, [conv.id]))).update(
            {"is_private": now_private}, synchronize_session=False
        )
    out = {"status": "ok", "conversation_id": str(conv.id),
           "memory_scope_type": conv.memory_scope_type,
           "project_id": str(conv.project_id) if conv.project_id else None}
    db.commit()
    return out


def branches_alike(db: Session, conv: Conversation) -> None:
    """What a person chooses for a chat holds in every version of it. The caller commits."""
    same = ("memory_scope_type", "cluster_ids", "included_conversation_ids", "excluded_conversation_ids", "excluded_cluster_ids", "used_elsewhere", "project_id", "title")
    others = [i for i in branches.versions(db, [conv.id]) if i != conv.id]
    if others:
        db.query(Conversation).filter(Conversation.id.in_(others)).update({name: getattr(conv, name) for name in same}, synchronize_session=False)


def get_scope(db: Session, conv_id: str) -> dict:
    conv = db.query(Conversation).filter_by(id=uuid.UUID(conv_id)).first()
    if not conv:
        raise NotFoundError("Conversation not found")
    return {
        "conversation_id": str(conv.id),
        "memory_scope_type": conv.memory_scope_type,
        "cluster_ids": [str(cid) for cid in (conv.cluster_ids or [])],
        "included_conversation_ids": [
            str(cid) for cid in (conv.included_conversation_ids or [])],
        "excluded_conversation_ids": [
            str(cid) for cid in (conv.excluded_conversation_ids or [])],
        "excluded_cluster_ids": [
            str(cid) for cid in (conv.excluded_cluster_ids or [])],
        "project_id": str(conv.project_id) if conv.project_id else None,
    }


def resolve_retrieval_scope(db: Session, conv: Optional[Conversation], look_in: Optional[list] = None, only_this_chat: bool = False, topics: Optional[list] = None) -> dict:
    """What this chat may search (`_chosen_scope`), kept to its own version of every chat (src/memory/branches.py)."""
    scope = {"conversation_ids": branches.with_beginnings(db, [conv.id])} if only_this_chat and conv is not None else _chosen_scope(db, conv, look_in, topics)
    named = [*(look_in or []), *((conv.included_conversation_ids or []) if conv is not None and conv.memory_scope_type == "manual" else [])]
    not_here = branches.unheard(db, conv.id if conv is not None else None, named)
    if not_here.messages:
        scope["exclude_message_ids"] = not_here.messages
    if not_here.facts:
        scope["still_true_facts"] = not_here.facts
    return scope


def _chosen_scope(db: Session, conv: Optional[Conversation], look_in: Optional[list] = None, topics: Optional[list] = None) -> dict:
    """C6: the ONE place a conversation row becomes a retrieval scope dict.

    Both request paths call this — `chat_completions` and `retrieval_svc.
    context_for` (the MCP `ice_context` pull). They used to build the dict
    separately, and the copies had already drifted: the service path never set
    the incognito flags, so an MCP pull inside a 'none' conversation ran the
    RAG and procedural legs against global memory. One resolver, no drift.

    Precedence, most explicit first:
      none      → incognito: reads only itself, codex resolves the empty set,
                  rag/procedural are skipped downstream. Exclusions are moot.
      manual    → the user's own pick wins: a CLOSED conversation set (itself +
                  included_conversation_ids). A project attachment still
                  contributes `project_id` — the code graph and project
                  conventions are not a conversation, and detaching is a
                  separate act — but it no longer chooses the conversations.
      attached  → the project's conversations (E1/D11).
      project   → unattached, the same as chat (its name before 2026-12-23).
      chat      → this conversation alone, also when attached.
      all       → unscoped, also when attached; the project's notes and code
                  still come along.
      auto      → unscoped; the legs' `is_private = FALSE` invariant applies.

    Whatever is unscoped, or scoped to a project, never holds what is
    `kept_apart`; a chat picked by hand is used even so.

    *look_in* — conversations named for this one message ("@that chat"). It
    replaces everything above: this conversation and those, nothing else.
    *topics* — the same with topics: what is in any of them, whichever chat it
    was said in, beside the chats named with them.

    A chat that uses chosen topics (`cluster_ids`) searches what is in any of
    them and always itself (`cluster_own`): within everything or its project,
    or, in a "manual" chat, together with the chats picked there.

    Explicitly chosen clusters are marked `cluster_ids_explicit` so the
    orchestrator's automatic picker cannot overwrite them (it did: a hand-
    picked set only survived when the picker happened to return nothing).
    """
    scope: dict = {}
    if conv is None:
        apart = kept_apart(db)
        return {"exclude_conversation_ids": sorted(apart)} if apart else scope

    if topics:
        named = branches.with_beginnings(db, [conv.id, *(look_in or [])])
        scope.update(cluster_ids=family(db, topics), cluster_ids_explicit=True, cluster_own=named)
        if apart := kept_apart(db, conv) - set(named):
            scope["exclude_conversation_ids"] = sorted(apart)
        if conv.project_id:
            scope.update(project_id=str(conv.project_id), only_named=True)
        return scope

    if look_in:
        scope["conversation_ids"] = branches.with_beginnings(db, [conv.id, *look_in])
        if conv.project_id:
            scope.update(project_id=str(conv.project_id), only_named=True)
        return scope

    own = branches.with_beginnings(db, [conv.id])        # this chat and what it begins with
    if conv.memory_scope_type == "none":
        scope["conversation_id"] = str(conv.id)
        scope["isolated"] = True
        scope["incognito"] = True
        if len(own) > 1:
            scope["conversation_ids"] = own
        return scope

    if conv.project_id:
        scope["project_id"] = str(conv.project_id)

    if conv.memory_scope_type == "manual":
        # One that was made private after it was picked is private from then on.
        open_now = {r.id for r in db.query(Conversation.id).filter(
            Conversation.id.in_(conv.included_conversation_ids or []), Conversation.memory_scope_type != "none")}
        scope["conversation_ids"] = list(dict.fromkeys([*own, *branches.with_beginnings(
            db, [i for i in conv.included_conversation_ids or [] if i in open_now])]))
    elif conv.memory_scope_type == "chat" or (conv.memory_scope_type == "project" and not conv.project_id):
        scope["conversation_ids"] = own
    elif conv.project_id and conv.memory_scope_type != "all":
        proj_convs = db.query(Conversation.id).filter(
            Conversation.project_id == conv.project_id,
            Conversation.memory_scope_type != "none",
        ).all()
        scope["conversation_ids"] = list(dict.fromkeys([*(str(c.id) for c in proj_convs), *own]))

    if conv.cluster_ids:
        scope["cluster_ids"] = family(db, conv.cluster_ids)
        scope["cluster_ids_explicit"] = True
        scope["cluster_own"] = scope.pop("conversation_ids") if conv.memory_scope_type == "manual" else own

    # Exclusions apply in every mode (user decision 2026-07-28) — an exclusion
    # you set is an exclusion that holds, with no hidden precondition on how
    # this conversation happens to be scoped.
    excluded = {str(cid) for cid in branches.versions(db, conv.excluded_conversation_ids or [])}
    if conv.memory_scope_type not in ("manual", "chat"):
        excluded |= kept_apart(db, conv)
    elif conv.memory_scope_type == "manual" and conv.cluster_ids:       # a topic does not open a chat kept to itself; picking that chat does
        excluded |= kept_apart(db, conv) - set(scope["cluster_own"])
    if excluded:
        scope["exclude_conversation_ids"] = sorted(excluded)
        # Subtract from the closed set too, so an excluded conversation cannot
        # be re-admitted by having been picked. Postgres `= ANY('{}')` is
        # false, so an emptied set correctly matches nothing (_conv_scope_filter
        # tests the key for presence, not truthiness).
        if scope.get("conversation_ids") is not None:
            scope["conversation_ids"] = [
                cid for cid in scope["conversation_ids"] if cid not in excluded]
        if scope.get("cluster_own"):
            scope["cluster_own"] = [cid for cid in scope["cluster_own"] if cid not in excluded]
    if conv.excluded_cluster_ids:
        scope["exclude_cluster_ids"] = family(db, conv.excluded_cluster_ids)

    _apply_document_visibility(db, conv, scope)
    return scope


def _apply_document_visibility(db: Session, conv: Conversation,
                               scope: dict) -> None:
    """C12: documents are OPT-IN everywhere, expressed in C6's vocabulary.

    A document is its own conversation (`conversations.kind <> 'chat'`), and
    its TEXT is readable only where it is *currently* enabled — an upload is
    enabled in the uploading conversation and nowhere else, and any
    conversation may toggle it on for a few prompts and off again (D3). So:

      * closed-set modes (manual / project / attached) — the enabled document
        conversations are ADDED to `conversation_ids`, because a closed set
        that does not name them would filter them straight back out;
      * open mode (auto) — every document conversation that is NOT enabled
        here is added to `exclude_conversation_ids`, which the legs' existing
        `_exclusion_filter` already applies.

    KNOWLEDGE is scoped separately (D4). A document whose `knowledge_shared`
    latch has tripped — a second conversation has enabled it at some point,
    which is the signal that it is real working knowledge rather than a
    one-off dump — keeps its codex/procedural facts visible everywhere even
    where its text is not. That is why the deny set gets its own key instead
    of reusing the text exclusion.

    Incognito returns before this runs (`none` reads only itself, D5).
    """
    rows = db.execute(sql_text(
        "SELECT c.id, COALESCE(d.knowledge_shared, FALSE) AS shared, "
        "       COALESCE(l.enabled, FALSE) AS enabled "
        "FROM conversations c "
        "LEFT JOIN documents d ON d.conversation_id = c.id "
        "LEFT JOIN document_links l "
        "       ON l.document_id = d.id AND l.conversation_id = :me "
        "WHERE c.kind <> 'chat'"), {"me": conv.id}).fetchall()
    if not rows:
        return          # no documents in the store — nothing to add anywhere

    enabled = {str(r.id) for r in rows if r.enabled}
    hidden = {str(r.id) for r in rows if not r.enabled}
    # Text the user excluded by hand stays excluded even if a document is
    # enabled — C6's rule that an exclusion has no hidden precondition.
    excluded = set(scope.get("exclude_conversation_ids") or ())
    enabled -= excluded
    if scope.get("cluster_own") is not None:
        scope["cluster_own"] = [*scope["cluster_own"], *sorted(enabled)]

    if scope.get("conversation_ids") is not None:
        present = set(scope["conversation_ids"])
        scope["conversation_ids"] = scope["conversation_ids"] + sorted(
            enabled - present)
    elif hidden:
        scope["exclude_conversation_ids"] = sorted(excluded | hidden)

    # The deny set: hand-excluded conversations, plus hidden documents whose
    # knowledge has NOT been promoted. Set only when it would differ from the
    # text exclusion, so C6-only stores keep the shipped fallback path.
    unpromoted_hidden = {str(r.id) for r in rows
                         if not r.enabled and not r.shared}
    knowledge_denied = excluded | unpromoted_hidden
    if knowledge_denied != set(scope.get("exclude_conversation_ids") or ()):
        scope["exclude_knowledge_conversation_ids"] = sorted(knowledge_denied)


def override_tags(db: Session, batch_id: str, topic_labels: List[str],
                  intent_labels: List[str], context_reliance: str) -> dict:
    """C3: record a manual label correction (feeds the consent-gated
    fine-tune's curated set)."""
    entry = CuratedLabel(
        batch_id=uuid.UUID(batch_id),
        prompt="",
        corrected_topic_labels=topic_labels,
        corrected_intent_labels=intent_labels,
        corrected_context_reliance=context_reliance,
        created_at=datetime.now(timezone.utc),
    )
    db.add(entry)
    db.flush()
    out = {"status": "ok", "id": str(entry.id)}   # capture before commit
    db.commit()
    return out
