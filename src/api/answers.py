"""An answer in the shape an app asked for, and the memories it was given."""
import inspect
import json
import time
import uuid
from contextlib import aclosing

from src.memory.models import EpisodicMemory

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


def used_memories(db, fragments) -> list:
    """What the prompt holds, in its order: the kind of memory, its words, the chat it came from and when it was said."""
    ids = {f.source_batch_id for f in fragments if f.source_type == "episodic" and f.source_batch_id}
    when = dict(db.query(EpisodicMemory.id, EpisodicMemory.timestamp).filter(EpisodicMemory.id.in_(ids)).all()) if ids else {}
    when = {str(k): v.isoformat() for k, v in when.items() if v}
    return [dict(kind=f.source_type, text=f.text[:SHOWN], cut=len(f.text) > SHOWN, conversation_id=str(f.conversation_id) if f.conversation_id else None,
                 when=when.get(str(f.source_batch_id))) for f in fragments]
