"""What a person said about answers and memories, as the search and the prompt read it.

wrong / changed  the exchange stays, and the model is told beside it that it is not true (any more) and what is true instead. What only that exchange's
                 answer claimed is no fact any more: a fact the assistant said is not used while every exchange it comes from is marked.
not_here         this memory is not used in that chat; every other chat may still use it.
good             kept with the exchange for the person and for tests of their own. It changes no search: lifting used memories was measured and found nothing.
"""
from dataclasses import replace

from sqlalchemy import text

from src.memory.branches import unheard, versions
from src.memory.models import Feedback
from src.memory.tokens import count as count_tokens

UNTRUE = ("wrong", "changed")


def left_out(db, conversation_id) -> set:
    """Ids of messages and facts the person does not want in this chat."""
    if db is None or not conversation_id:
        return set()
    rows = db.query(Feedback.message_id, Feedback.fact_id).filter(Feedback.conversation_id.in_(versions(db, [conversation_id])), Feedback.verdict == "not_here").all()
    return {str(m or f) for m, f in rows}


def disowned_facts(db, fact_ids) -> set:
    """Of these facts, the ones the assistant said in answers that are all marked as not true."""
    if not fact_ids:
        return set()
    return {str(i) for i in db.execute(text("""
        SELECT f.id FROM codex_facts f WHERE f.id = ANY(CAST(:ids AS uuid[])) AND f.speaker <> 'user' AND EXISTS (SELECT 1 FROM feedback)
          AND NOT EXISTS (SELECT 1 FROM codex_fact_sources s WHERE s.fact_id = f.id AND NOT EXISTS (
              SELECT 1 FROM feedback m WHERE m.message_id = s.episodic_id AND m.verdict IN ('wrong', 'changed')))
          AND EXISTS (SELECT 1 FROM codex_fact_sources s WHERE s.fact_id = f.id)"""), {"ids": [str(i) for i in fact_ids]}).scalars()}


def marks(db, message_ids, conversation_id=None) -> dict:
    """message id -> the words that go beside it in a prompt of this chat."""
    ids = [i for i in message_ids if i]
    if db is None or not ids:
        return {}
    out = {}
    rows = db.query(Feedback).filter(Feedback.message_id.in_(ids), Feedback.verdict.in_(UNTRUE)).order_by(Feedback.created_at).all()
    elsewhere = set(unheard(db, conversation_id).marks) if any(r.noticed_by_ice for r in rows) else ()      # understood from another version of a chat
    for row in rows:
        if str(row.id) in elsewhere:
            continue
        said = "is not true any more" if row.verdict == "changed" else "is wrong"
        out[str(row.message_id)] = f"[On {row.created_at:%Y-%m-%d} the person said this {said}" + (f". What is true: {row.note}" if row.note else "") + "]"
    return out


def with_marks(db, fragments, conversation_id=None) -> list:
    """The same pieces; one from a marked exchange carries the person's word on it."""
    said = marks(db, {f.source_batch_id for f in fragments if f.source_type == "episodic"}, conversation_id)
    if not said:
        return fragments
    out = []
    for f in fragments:
        mark = said.get(str(f.source_batch_id)) if f.source_type == "episodic" else None
        out.append(replace(f, text=f"{f.text}\n{mark}", token_count=f.token_count + count_tokens(mark)) if mark else f)
    return out
