"""Sorts what is said into topics that go across chats (what they are and what a person does with them: src/services/topics.py).

Three steps. The background model reads the new exchanges of a chat, twenty at a time, and writes one line on each subject. Those lines are grouped by
meaning: a subject goes to the topic whose lines are nearest on average, or begins a new one, and topics that have grown alike become one. The model
then names what has grown. It is asked only what a small model does well. Asked to choose or invent the topic itself, it made "Miscellaneous", "Interests"
and "Work", and cut one story into fifteen; the messages themselves cannot be grouped, because "continue" is nearest to "continue".

What the person said holds: an exchange they took out of a topic is not put back, a name they gave is not changed, a topic they named, corrected or parted
is not joined to another, and one they removed is not made again (what comes near it goes nowhere). Their corrections move the lines too, so what is like
a corrected exchange goes the same way later."""
import json
import time
import uuid

import numpy as np
import structlog
from pgvector.sqlalchemy import Vector
from sqlalchemy import bindparam, text

from src.api.config import settings
from src.memory import branches
from src.memory.cluster_labels import rebase_cold_members
from src.memory.models import ContextCluster, TopicPart, TopicSays
from src.memory.source import source_units
from src.services import topics

logger = structlog.get_logger("ice.workers.topics")

AT_ONCE = 20                         # exchanges in one question
NAME_AT = (2, 4, 8, 16, 32, 64, 128)     # subjects in a topic when its name is looked at again

SUBJECTS = """Below is a chat between a person and an assistant, the person's messages numbered. Say what it is about, so that it can be found again among all their chats.
{before}
{chat}

Give the subjects of the chat: usually one, two or three only when it really moves to something else. A subject is a part of the person's life, their work, an interest, a project, a story they are writing; never the kind of request. Details are not subjects of their own: hotel and flight are one journey, the characters and scenes of one story are that story.
For each subject: "messages", the numbers of the messages about it; "subject", its name in two to five words; "about", one sentence on what the person said or wanted there.
A message that only goes on with what was said ("continue", "thanks", "shorter") belongs to the subject before it. Leave out messages about nothing in particular (greetings, tests, talk about the assistant itself); if there is nothing else, give an empty list."""
SUBJECTS_FORM = {"type": "object", "required": ["subjects"], "properties": {"subjects": {"type": "array", "items": {
    "type": "object", "required": ["messages", "subject", "about"], "properties": {
        "messages": {"type": "array", "items": {"type": "integer"}}, "subject": {"type": "string"}, "about": {"type": "string"}}}}}}

NAME = """These are things one person talked about with an assistant. They are kept in one folder:
{subjects}

Write the label for the folder: the subject all or most of these share, in one to three words, as plain and as exact as it can be. For parts of one story or one project, its own name."""

BELONGS = """These are subjects one person talked about with an assistant:
{said}

The person has made a folder and called it:
{topic}

Give the numbers of the subjects that belong in this folder. One that only shares a word with it, or is only near it, does not belong. None may belong: then give no number."""


def _short(words: str, most: int) -> str:
    words = " ".join((words or "").split())
    return words if len(words) <= most else f"{words[:most * 2 // 3]} … {words[-(most // 3):]}"


def _said(row, most: int = 500) -> str:
    parts = {}
    for unit in source_units(row):
        parts[unit.role] = f"{parts.get(unit.role, '')} {unit.text}"
    said = _short(parts.get("user") or parts.get("unknown") or "", most)
    return said + (f" (with it: {_short(parts['document'], 160)})" if parts.get("document") else "")


def _answered(row) -> str:
    return _short(" ".join(u.text for u in source_units(row) if u.role == "assistant"), 160)


def _ask(prompt: str, form: dict, most: int) -> dict:
    from src.workers.bg_client_factory import bg_timeout, get_bg_client, get_bg_model_name, json_schema
    from src.workers.completion_text import complete_text
    done = get_bg_client().chat.completions.create(model=get_bg_model_name(), messages=[{"role": "user", "content": prompt}], temperature=0.0,
                                                   max_tokens=most, timeout=max(60.0, bg_timeout(most)), response_format=json_schema("topics", form))
    return json.loads(complete_text(done))


def run_topics(db, seq: int = 0) -> dict:
    """Sorts for a few minutes, the chats last written in first, and puts the rest at the end of the queue."""
    from src.workers.runtime import get_runtime, yield_if_user_active
    until, done, failed = time.monotonic() + settings.topics_run_seconds, dict(chats=0, sorted=0), []
    while time.monotonic() < until:
        chat = db.execute(text(f"""SELECT conversation_id FROM ({topics.UNREAD}) u WHERE conversation_id <> ALL(CAST(:failed AS uuid[]))
            GROUP BY conversation_id ORDER BY max(timestamp) DESC NULLS LAST, conversation_id LIMIT 1"""), {"failed": failed}).scalar()
        if chat is None:
            break
        yield_if_user_active("topics.chat")
        try:
            done["sorted"] += sort_part(db, chat)
            done["chats"] += 1
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:      # an answer that is no answer; the chat is tried again another time
            db.rollback()
            failed.append(str(chat))
            logger.warning("topics_chat_not_sorted", chat=str(chat), error=type(exc).__name__, reason=str(exc)[:200])
    done["joined"] = join_alike(db)
    done["named"] = name_grown(db)
    left = topics.waiting(db)
    if left and done["sorted"] and time.monotonic() >= until and (runtime := get_runtime()) is not None:
        runtime.enqueue("topics", seq=seq + 1)
    logger.info("topics_sorted", **done, failed=len(failed), left=left)
    return dict(**done, failed=len(failed), left=left)


def sort_part(db, chat) -> int:
    """The next exchanges of one chat that are not sorted yet; how many they were."""
    rows = db.execute(text(" UNION ALL ".join(f"""
        SELECT m.id, m.raw_text, m.source_spans, m.timestamp FROM {table} m
        WHERE m.conversation_id = :chat AND NOT m.is_private AND NOT EXISTS (SELECT 1 FROM topic_read r WHERE r.exchange_id = m.id)
              {"AND NOT EXISTS (SELECT 1 FROM episodic_memory e WHERE e.id = m.id)" if table == "cold_storage" else ""}"""
        for table in ("episodic_memory", "cold_storage")) + " ORDER BY timestamp, id LIMIT :most"), {"chat": chat, "most": AT_ONCE}).all()
    begun = [uuid.UUID(c) for c in branches.with_beginnings(db, [chat])]
    earlier = list(dict.fromkeys(s for (s,) in db.query(TopicPart.subject).filter(TopicPart.conversation_id.in_(begun)).order_by(TopicPart.at.desc())))[:3]
    before = f"\nEarlier in this chat it was about: {'; '.join(earlier)}. Where it goes on with one of these, give that same name.\n" if earlier else ""
    listed = "\n".join(f"{n}. {_said(r)}" + (f"\n   (answered: {a})" if (a := _answered(r)) else "") for n, r in enumerate(rows, 1))
    never, goes = topics.taken_out(db, [r.id for r in rows]), {}
    for part in _ask(SUBJECTS.format(before=before, chat=listed), SUBJECTS_FORM, 1200)["subjects"]:
        inside = [rows[n - 1].id for n in dict.fromkeys(part["messages"]) if 0 < n <= len(rows)]
        subject, about = " ".join(part["subject"].split())[:80], " ".join(part["about"].split())[:300]
        if inside and subject:
            topic = _place(db, chat, subject, about, inside)
            if topic.removed_at is None:
                goes.setdefault(topic.id, []).extend(i for i in inside if (i, topic.id) not in never)
    for topic, inside in goes.items():
        topics.put(db, topic, inside)
    db.execute(text("""INSERT INTO topic_read (exchange_id) SELECT id FROM episodic_memory WHERE id = ANY(CAST(:ids AS uuid[]))
        UNION SELECT id FROM cold_storage WHERE id = ANY(CAST(:ids AS uuid[])) ON CONFLICT DO NOTHING"""), {"ids": [str(r.id) for r in rows]})
    db.commit()
    return len(rows)


def _place(db, chat, subject: str, about: str, inside) -> ContextCluster:
    """The topic a subject belongs to. One it was in before in this chat; the nearest, when near enough; or a new one."""
    top = topics.tops(db)
    for part in db.query(TopicPart).filter_by(conversation_id=chat):
        if part.subject.casefold() == subject.casefold():
            part.exchanges = list(dict.fromkeys([*part.exchanges, *inside]))
            return db.get(ContextCluster, top[part.topic_id])
    vector = topics.meaning(f"{subject}: {about}" if about else subject)
    near = {}
    for r in db.execute(text("SELECT topic_id, sum(1 - (embedding <=> :v)) AS alike, count(*) AS n FROM topic_parts WHERE embedding IS NOT NULL GROUP BY topic_id")
                        .bindparams(bindparam("v", type_=Vector)), {"v": vector}):
        alike, n = near.get(top[r.topic_id], (0, 0))
        near[top[r.topic_id]] = (alike + r.alike, n + r.n)
    best = max(near, key=lambda t: near[t][0] / near[t][1], default=None)
    if best is None or near[best][0] / near[best][1] < settings.topics_alike:
        row = ContextCluster(name=subject, description="", topic=True)
        db.add(row)
        db.flush()
        best = row.id
    db.add(TopicPart(topic_id=best, conversation_id=chat, subject=subject, about=about, exchanges=inside, embedding=vector))
    db.flush()
    return db.get(ContextCluster, best)


def join_alike(db) -> int:
    """Topics that have grown alike become one. Only ICE's own ones go into another; a chat that uses one goes on with the other."""
    top, rows = topics.tops(db), {r.id: r for r in db.query(ContextCluster).filter(ContextCluster.topic).all()}
    lines = {}
    for r in db.execute(text("SELECT topic_id, sum(embedding)::text AS total, count(*) AS n FROM topic_parts WHERE embedding IS NOT NULL GROUP BY topic_id")):
        total, n = lines.get(top[r.topic_id], (0, 0))
        lines[top[r.topic_id]] = (total + np.array(json.loads(r.total)), n + r.n)
    told = {top[t] for (t,) in db.query(TopicSays.topic_id).distinct()}
    theirs = {t for t in lines if rows[t].named_by_person or rows[t].removed_at or t in told or any(at == t != part for part, at in top.items())}
    ids = [t for t in lines if rows[t].removed_at is None]
    joined = 0
    while len(ids) > 1:
        middle = np.array([lines[t][0] / lines[t][1] for t in ids])
        alike = middle @ middle.T
        own = np.array([t not in theirs for t in ids])
        alike[~(own[:, None] | own[None, :])] = -1
        np.fill_diagonal(alike, -1)
        a, b = np.unravel_index(int(alike.argmax()), alike.shape)
        if alike[a, b] < settings.topics_alike:
            break
        a, b = ids[a], ids[b]
        keep, gone = (a, b) if b not in theirs and (a in theirs or lines[a][1] >= lines[b][1]) else (b, a)
        _into(db, rows[gone], rows[keep])
        lines[keep] = (lines[keep][0] + lines[gone][0], lines[keep][1] + lines[gone][1])
        ids.remove(gone)
        joined += 1
    db.commit()
    return joined


def _into(db, gone: ContextCluster, keep: ContextCluster) -> None:
    ids = {"gone": gone.id, "keep": keep.id}
    never = {e for e, t in db.query(TopicSays.exchange_id, TopicSays.topic_id).filter(~TopicSays.belongs) if t == keep.id}
    held = [i for (i,) in db.execute(text("SELECT episodic_id FROM episodic_cluster_links WHERE cluster_id = :gone"), ids)]
    db.execute(text("DELETE FROM episodic_cluster_links WHERE cluster_id = :gone"), ids)
    topics.put(db, keep.id, [i for i in held if i not in never])
    db.execute(text("UPDATE topic_parts SET topic_id = :keep WHERE topic_id = :gone"), ids)
    rebase_cold_members(db, gone.id, keep.id)
    keep.called_before = list(dict.fromkeys([*(keep.called_before or []), gone.name, *(gone.called_before or [])]))
    db.flush()
    db.delete(gone)
    db.flush()


def name_grown(db) -> int:
    """A topic is called what the first thing in it was about. With more in it, the model says what all of it is."""
    top, held = topics.tops(db), {}
    for topic, subject in db.query(TopicPart.topic_id, TopicPart.subject).filter(TopicPart.conversation_id.isnot(None)).order_by(TopicPart.at):
        held.setdefault(top[topic], []).append(subject)
    named = 0
    for topic, subjects in held.items():
        row, size = db.get(ContextCluster, topic), sum(len(subjects) >= n for n in NAME_AT)
        if row.named_by_person or row.removed_at is not None or size <= row.named_at:
            continue
        step = max(1, len(subjects) // 12)
        try:
            name = " ".join(_ask(NAME.format(subjects="\n".join(f"- {s}" for s in dict.fromkeys(subjects[::step][:14]))), {
                "type": "object", "required": ["name"], "properties": {"name": {"type": "string"}}}, 40)["name"].split())[:80]
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            logger.warning("topic_name_kept", topic=str(topic), reason=str(exc)[:200])
            continue
        row.named_at = size
        taken = {r.name.casefold() for r in db.query(ContextCluster).filter(ContextCluster.topic, ContextCluster.id != topic)}
        if name and name.casefold() != row.name.casefold() and name.casefold() not in taken:
            row.called_before = list(dict.fromkeys([*(row.called_before or []), row.name]))
            row.name, named = name, named + 1
        db.commit()
    return named


def fill(db, topic_id: str) -> dict:
    """What was already said that belongs in a topic the person has just made. The model picks among the subjects nearest to it; shown the messages
    themselves, it put jokes and a salad under "selling old things". What is not sorted yet comes when it is."""
    row = db.get(ContextCluster, uuid.UUID(str(topic_id)))
    if row is None or not row.topic or row.removed_at is not None:
        return dict(looked_at=0, put_in=0)
    words = row.name + (f": {row.description}" if row.description else "")
    lines = {}
    for line in db.execute(text("""SELECT subject, about, exchanges, conversation_id FROM topic_parts WHERE conversation_id IS NOT NULL AND embedding IS NOT NULL
            ORDER BY embedding <=> :v""").bindparams(bindparam("v", type_=Vector)), {"v": topics.meaning(words)}):
        lines.setdefault((line.conversation_id, line.subject), (line.about, set()))[1].update(line.exchanges)       # one subject can be in several topics
    near, found = list(lines.items())[:settings.topics_fill_subjects], []
    for at in range(0, len(near), 30):
        part = near[at:at + 30]
        got = _ask(BELONGS.format(topic=words, said="\n".join(f"{n}. {subject}: {about}" for n, ((_, subject), (about, _)) in enumerate(part, 1))),
                   {"type": "object", "required": ["numbers"], "properties": {"numbers": {"type": "array", "items": {"type": "integer"}}}}, 300)["numbers"]
        inside = [i for n in dict.fromkeys(got) if 0 < n <= len(part) for i in part[n - 1][1][1]]
        found += inside
        if not inside:               # nearest first: nothing among these, nothing further on
            break
    never = topics.taken_out(db, found)
    found = [i for i in dict.fromkeys(found) if (i, row.id) not in never]
    topics.put(db, row.id, found)
    topics.teach(db, row.id, found)
    db.commit()
    logger.info("topic_filled", topic=str(row.id), looked_at=len(near), put_in=len(found))
    return dict(looked_at=len(near), put_in=len(found))
