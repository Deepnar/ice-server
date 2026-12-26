"""An answer in the shape an app asked for, and the memories it was given."""
import inspect
import json
import math
import time
import uuid
from contextlib import aclosing

from src.memory.models import Conversation, EpisodicMemory
from src.services import attachments
from src.retrieval.orchestrator import HybridRetrievalOrchestrator

SHOWN = 600                                      # characters of each memory kept beside an answer


async def _each(chunks):
    """Every chunk; and when the reader leaves half way, the source is closed at once (it is what tells ICE the answer has ended)."""
    if not inspect.isasyncgen(chunks):
        for chunk in chunks:
            yield chunk
        return
    async with aclosing(chunks):
        async for chunk in chunks:
            yield chunk


async def only_the_answer(chunks):
    """OpenAI's stream alone. ICE's own events (what it classified and recalled) are left out: other apps do not expect them.
    When no answer came, the reason is sent as an error, never as silence."""
    failed, answered = None, False
    async with aclosing(_each(chunks)) as source:
        async for chunk in source:
            if chunk.startswith("event: "):
                if chunk.startswith("event: degraded"):
                    failed = json.loads(chunk.split("data: ", 1)[1])
                continue
            answered = answered or '"content"' in chunk
            yield chunk
    if failed and not answered:
        yield "data: " + json.dumps({"error": {"message": f"ICE got no answer from the model: {failed.get('message') or failed.get('reason')}", "type": "upstream_error"}}) + "\n\n"
        yield "data: [DONE]\n\n"


async def collect(chunks, model: str) -> dict:
    """The whole answer as one chat.completion object."""
    parts, usage, finish, failed, pending = [], None, None, None, ""
    async for chunk in _each(chunks):
        if chunk.startswith("event: "):
            if chunk.startswith("event: degraded"):
                failed = json.loads(chunk.split("data: ", 1)[1])
            continue
        pending += chunk
        *lines, pending = pending.split("\n")
        for line in lines:
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            data = json.loads(line[6:])
            usage = data.get("usage") or usage
            for choice in data.get("choices") or []:
                parts.append((choice.get("delta") or {}).get("content") or "")
                finish = choice.get("finish_reason") or finish
    if failed and not "".join(parts):
        return {"error": {"message": f"ICE got no answer from the model: {failed.get('message') or failed.get('reason')}", "type": "upstream_error"}}
    return {"id": f"chatcmpl-{uuid.uuid4().hex[:12]}", "object": "chat.completion", "created": int(time.time()), "model": model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "".join(parts)}, "finish_reason": finish or "stop"}],
            **({"usage": usage} if usage else {})}


FOUND_BY = {"bm25": "words", "vector": "meaning", "chunks": "meaning", "cold": "archive", "fallback": "meaning", "procedural": "habit", "batch_summary": "summary"}


def used_memories(db, fragments, question: str = "") -> list:
    """What the prompt holds, in its order, and why each piece is there.

    `found_by`: the searches that brought it: words, meaning, name (someone or something the question names), archive, habit, summary. `shared_words`: the
    question's words it holds. `place`: 1 for the piece that fits the question best. `fit`: the reranker's own estimate that it helps, 0 to 1; none when the
    reranker did not read. `said_in`: where it was said, so an app can open it. `files`: pictures and sound sent there.
    `file`: path and line, for a part of the project's own documents.
    """
    rows = {str(r) for f in fragments for r in (f.fact_source_row_ids or ((f.source_batch_id,) if f.source_type == "episodic" and f.source_batch_id else ()))}
    said = {str(i): dict(message=str(i), chat=str(c), title=title, when=at.isoformat() if at else None) for i, c, title, at in
            db.query(EpisodicMemory.id, EpisodicMemory.conversation_id, Conversation.title, EpisodicMemory.timestamp)
            .outerjoin(Conversation, Conversation.id == EpisodicMemory.conversation_id).filter(EpisodicMemory.id.in_(rows)).all()} if rows else {}
    files = attachments.of(db, said) if said else {}
    place = {id(f): n for n, f in enumerate(sorted(fragments, key=lambda f: -f.score), 1)}
    asked, out = HybridRetrievalOrchestrator._extract_prompt_keywords(question or ""), []
    for f in fragments:
        source = sorted((said[r] for r in map(str, f.fact_source_row_ids or (f.source_batch_id,)) if r in said), key=lambda s: s["when"] or "")
        found = f.found_by or [FOUND_BY.get(leg, leg) for leg in (f.leg or "").split("+") if leg]
        out.append(dict(id=(f.origin_fact_ids or (f.source_batch_id,))[0], kind=f.source_type, file=f.file, text=f.text[:SHOWN], cut=len(f.text) > SHOWN,
                        conversation_id=str(f.conversation_id) if f.conversation_id else None, when=source[0]["when"] if source else None,
                        found_by=list(dict.fromkeys(found)), shared_words=sorted(asked & HybridRetrievalOrchestrator._extract_prompt_keywords(f.text)),
                        place=place[id(f)], fit=round(1 / (1 + math.exp(-f.fit)), 3) if f.fit is not None else None, said_in=source[:5],
                        files=[{k: a[k] for k in ("id", "kind", "name")} for s in source[:5] for a in files.get(s["message"], [])]))
    return out


def about_the_search(memory, fragments) -> dict:
    """Whether memory was looked in for this message, what came of it, and in plain words why nothing was used when nothing was."""
    search = memory.search or {}
    why = (None if fragments else "It reads as a message that needs no memory." if memory.action == "keep" and not memory.retrieve
           else "The question and what must go with it fill the model's memory." if memory.action == "required_overflow"
           else "Something was found, but nothing that fits the question well enough." if search.get("found") else "Nothing was found in what this chat may use.")
    return dict(looked=bool(memory.retrieve or memory.search), found=search.get("found", 0), read=search.get("read", 0), given=len(fragments),
                tokens=sum(f.token_count for f in fragments), why_none=why)
