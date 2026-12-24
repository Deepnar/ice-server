"""After an exchange: did the person say that something ICE used, or the answer before, is not true (any more)?

A model reads the step (what was remembered, the answer, the reply) and says what the reply means; no words are looked for. What it finds applies at once,
is written in the review list, and can be undone. The fact writer runs first, so when the reply also says what is true now, the old fact is
already replaced by the new one and stays as history; only one that is still in use is taken out here.
"""
import json
import uuid

import structlog

from src.api.config import settings
from src.api.db import SessionLocal
from src.memory import facts as store
from src.memory.branches import said_in
from src.memory.models import CodexFact, EpisodicMemory, Feedback, ReviewQueue
from src.memory.source import source_units

logger = structlog.get_logger("ice.workers.not_true")

SYSTEM = """You read one step of a chat. MEMORIES are what the assistant knew, numbered. ANSWER is what it said to the person. REPLY is what the person wrote back.
First write what the REPLY means, in one short sentence.
Then judge the ANSWER and every memory by that meaning, in any language and any wording; a single word can say it:
- "holds": the reply does not touch it, or agrees with it, or only asks, jokes, thanks, gives an opinion, or wants something new.
- "changed": it was true, and the reply says it is not any more.
- "never": the reply says it is not true, or that it does not work.
A plan or wish for later changes nothing yet. When the answer was wrong because a memory is wrong, judge that memory the same way.
now: what is true instead, in one short sentence, only if REPLY says it; else empty."""


def _schema(memories: int) -> dict:
    """One judgement for the answer and one for each memory: asked for a list of the untrue ones, the model left it empty for most of them."""
    judged = {"type": "string", "enum": ["holds", "changed", "never"]}
    fields = {"reply_means": {"type": "string"}, "answer": judged, **{f"memory_{n}": judged for n in range(1, memories + 1)}, "now": {"type": "string"}}
    return {"type": "object", "additionalProperties": False, "properties": fields, "required": list(fields)}


def _ask(memories: list, asked: str, answer: str, reply: str) -> dict:
    from src.workers.bg_client_factory import bg_timeout, get_bg_client, get_bg_model_name, json_schema
    from src.workers.completion_text import complete_text
    known = "\n".join(f"{n}. {' '.join(m['text'].split())}" for n, m in enumerate(memories, 1)) or "(none)"
    cap = 250 + 12 * len(memories)
    done = get_bg_client().chat.completions.create(
        model=get_bg_model_name(), temperature=0.0, max_tokens=cap, timeout=bg_timeout(cap), response_format=json_schema("said_not_true", _schema(len(memories))),
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user", "content": f"MEMORIES\n{known}\n\nTHE PERSON ASKED\n{asked[:1500]}\n\nANSWER\n{answer[:3000]}\n\nREPLY\n{reply[:2000]}"}])
    return json.loads(complete_text(done))


def _faulted(asked: str, answer: str, reply: str) -> bool:
    """Asked a second time, alone, before the answer itself is marked: a plain change of subject was once taken for "that is wrong"."""
    from src.workers.bg_client_factory import bg_timeout, get_bg_client, get_bg_model_name, json_schema
    from src.workers.completion_text import complete_text
    fields = {"reply_means": {"type": "string"}, "finds_fault": {"type": "boolean"}}
    done = get_bg_client().chat.completions.create(
        model=get_bg_model_name(), temperature=0.0, max_tokens=150, timeout=bg_timeout(150),
        response_format=json_schema("finds_fault", {"type": "object", "additionalProperties": False, "properties": fields, "required": list(fields)}),
        messages=[{"role": "system", "content": "A person asked something, got an ANSWER and wrote a REPLY. finds_fault: true if the REPLY says, in any language or wording, that the ANSWER is wrong, "
                   "out of date or does not work, or reports an error that came from using it. False if it asks for something else, goes on to another subject, or finds no fault."},
                  {"role": "user", "content": f"THE PERSON ASKED\n{asked[:1500]}\n\nANSWER\n{answer[:3000]}\n\nREPLY\n{reply[:2000]}"}])
    return json.loads(complete_text(done))["finds_fault"]


def notice(message_id: str) -> dict:
    """The job: *message_id* is the exchange whose question may be such a reply."""
    if not settings.notice_not_true:
        return {"status": "off"}
    with SessionLocal() as db:
        turn = db.get(EpisodicMemory, uuid.UUID(message_id))
        if turn is None or turn.is_private:
            return {"status": "gone" if turn is None else "private"}
        before = (db.query(EpisodicMemory).filter(said_in(db, turn.conversation_id), EpisodicMemory.timestamp < turn.timestamp)
                  .order_by(EpisodicMemory.timestamp.desc()).first())
        if before is None or db.query(ReviewQueue.id).filter(ReviewQueue.item_type == "said_not_true", ReviewQueue.item_content["reply"].astext == message_id).first():
            return {"status": "nothing_before" if before is None else "done_before"}
        said = lambda row, role: "\n".join(u.text for u in source_units(row) if u.role == role)
        used = sorted((m for m in before.memories_used or [] if m.get("id") and m["kind"] in ("codex", "episodic")), key=lambda m: m.get("place") or 0)
        used = used[:settings.notice_not_true_memories]
        got = _ask(used, said(before, "user"), said(before, "assistant"), said(turn, "user") or turn.raw_text)
        now, marks, facts, about = " ".join(got["now"].split())[:500], [], [], []
        untrue = {n: got[f"memory_{n}"] for n in range(1, len(used) + 1) if got[f"memory_{n}"] != "holds"}
        if (not untrue and got["answer"] != "holds"              # the answer itself is only to blame when no memory is
                and _faulted(said(before, "user"), said(before, "assistant"), said(turn, "user") or turn.raw_text)):
            untrue = {0: got["answer"]}
        for n, how in untrue.items():
            verdict = "changed" if how == "changed" else "wrong"
            memory = used[n - 1] if n else {"kind": "episodic", "id": str(before.id), "text": said(before, "assistant")}
            if memory["kind"] == "codex":
                fact = db.get(CodexFact, uuid.UUID(memory["id"]))
                if fact is None or fact.valid_until is not None:         # already replaced by what the reply said
                    continue
                store.expire_fact(db, fact, turn.batch_id, "person_said_changed" if verdict == "changed" else "person_said_wrong")
                facts.append(str(fact.id))
            elif db.query(Feedback.id).filter(Feedback.message_id == uuid.UUID(memory["id"]), Feedback.verdict != "not_here").first():
                continue                                                 # the person's own word on it stands
            else:
                row = Feedback(id=uuid.uuid4(), conversation_id=turn.conversation_id, message_id=uuid.UUID(memory["id"]), verdict=verdict, note=now, noticed_by_ice=True)
                db.add(row)
                marks.append(str(row.id))
            about.append({"kind": memory["kind"], "id": memory["id"], "how": verdict})
        if about:
            db.add(ReviewQueue(item_type="said_not_true", status="applied", item_content={
                "chat": str(turn.conversation_id), "reply": message_id, "reply_means": got["reply_means"], "now": now, "about": about, "marks": marks, "facts": facts}))
        db.commit()
        logger.info("said_not_true", message_id=message_id, memories=len(used), facts=len(facts), marks=len(marks))
        return {"status": "ok", "facts": len(facts), "marks": len(marks)}
