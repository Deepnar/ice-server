"""Which chat a request belongs to, when the app does not say.

ICE's own apps send `X-ICE-Conversation-ID`. Every other chat app sends the whole chat again with each message, so the chat is
recognised by what the person has said in it so far: the questions before this one, in order, name the chat they were
asked in. Nothing here looks at how a message is worded.

An app's own small jobs (a title, tags, follow-up questions) arrive as one message that quotes the exchange that has just
ended. They are answered, and never stored or given memory: kept as chats, they would fill the store with ICE's own answers.
"""
import hashlib
import json
import re
import uuid
from collections import deque
from dataclasses import dataclass
from typing import Optional

import structlog

from src.memory.models import ChatKey, Conversation, EpisodicMemory
from src.memory.source import source_units
from src.services import attachments
from src.services.chat_memory import new_chat_scope

logger = structlog.get_logger("ice.api.client_chat")

ID_HEADERS = ("X-ICE-Conversation-ID", "X-OpenWebUI-Chat-Id", "X-Conversation-ID")
THINKING = re.compile(r"<think>.*?</think>|<details.*?</details>", re.S)
_recent = deque(maxlen=64)                       # (question, start of the answer) of the exchanges that just ended


@dataclass
class ChatRequest:
    message: str                                 # what the person just wrote
    before: list                                 # their earlier messages in this chat, oldest first
    last_answer: str                             # the answer they are replying to
    messages: list                               # the request's own messages, contents as text
    content: object = None                       # that message as it came, with its files


def text_of(content) -> str:
    """A message's words: a plain string, or the text parts of a list. One that is only files is called by their names."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        words = "\n".join(p["text"] for p in content if isinstance(p, dict) and isinstance(p.get("text"), str))
        return words if words.strip() else "".join(f"[{name}]" for name in attachments.names(content))
    return ""


def read(messages) -> ChatRequest:
    messages = [m for m in messages or [] if isinstance(m, dict)]
    plain = [dict(role=m.get("role"), content=text_of(m.get("content"))) for m in messages]
    asked = [i for i, m in enumerate(plain) if m["role"] == "user" and m["content"]]
    if not asked:
        return ChatRequest("", [], "", plain)
    last = asked[-1]
    answer = next((m["content"] for m in reversed(plain[:last]) if m["role"] == "assistant"), "")
    return ChatRequest(plain[last]["content"], [plain[i]["content"] for i in asked[:-1]], answer, plain, messages[last].get("content"))


def _squeeze(text: str) -> str:
    return " ".join(THINKING.sub(" ", text or "").split())


def key_of(asked) -> str:
    """The name of a chat after these questions."""
    return hashlib.sha256(json.dumps([_squeeze(t) for t in asked], ensure_ascii=False).encode()).hexdigest()


def named(headers) -> Optional[uuid.UUID]:
    """The chat the app names, if it does. An id that is not a UUID gets a fixed one of its own."""
    for name in ID_HEADERS:
        value = (headers.get(name) or "").strip()
        if value:
            try:
                return uuid.UUID(value)
            except ValueError:
                return uuid.uuid5(uuid.NAMESPACE_URL, f"ice-chat:{value}")
    return None


def _latest_answer(db, conversation_id) -> str:
    turn = (db.query(EpisodicMemory).filter_by(conversation_id=conversation_id)
            .order_by(EpisodicMemory.timestamp.desc()).first())
    return next((u.text for u in source_units(turn) if u.role == "assistant"), "") if turn else ""


def _recognised(db, request: ChatRequest) -> Optional[Conversation]:
    """The chat these earlier questions were asked in. Two chats that opened alike are told apart by the answer replied to."""
    if not request.before:
        return None
    rows = (db.query(Conversation).join(ChatKey, ChatKey.conversation_id == Conversation.id)
            .filter(ChatKey.key == key_of(request.before)).order_by(ChatKey.created_at.desc()).limit(20).all())
    if len(rows) > 1:
        said = _squeeze(request.last_answer)
        rows = [c for c in rows if said and _squeeze(_latest_answer(db, c.id)) == said] or rows
    return rows[0] if rows else None


def resolve(db, headers, request: ChatRequest) -> Conversation:
    """The conversation of this request, made if it is new, and ready to be recognised at the next message."""
    chat_id = named(headers)
    conv = db.query(Conversation).filter_by(id=chat_id).first() if chat_id else _recognised(db, request)
    if conv is None:
        conv = Conversation(id=chat_id or uuid.uuid4(), memory_scope_type=new_chat_scope())
        db.add(conv)
        db.flush()
        if request.before and not chat_id:       # a chat begun elsewhere: remembered from here on
            logger.info("chat_started_elsewhere", conversation_id=str(conv.id), earlier_questions=len(request.before))
    if not conv.title:
        conv.title = _squeeze(request.message)[:80] or None
    key = key_of([*request.before, request.message])
    if not db.query(ChatKey.id).filter_by(key=key, conversation_id=conv.id).first():
        db.add(ChatKey(key=key, conversation_id=conv.id))
    db.commit()
    return conv


def ended(question: str, answer: str) -> None:
    """Remember an exchange that has just ended, to know an app's own jobs about it."""
    question, answer = _squeeze(question), _squeeze(answer)[:80]
    if question and answer:
        _recent.append((question, answer))


def is_apps_own_job(headers, request: ChatRequest) -> bool:
    """One message on its own, in no named chat, that quotes both sides of an exchange that just ended."""
    if request.before or request.last_answer or named(headers):
        return False
    text = _squeeze(request.message)
    return any(q in text and a in text and len(text) > len(q) + len(a) for q, a in _recent)


def model_list(registry: dict, answering: str) -> dict:
    """OpenAI's list of models: ICE's own choice first, the model it answers with, then every other confirmed one."""
    names = ["ice-proxy", answering, *(n for n, m in registry.items() if m.get("confirmed"))]
    return {"object": "list", "data": [{"id": n, "object": "model", "created": 0, "owned_by": "ice"} for n in dict.fromkeys(names)]}
