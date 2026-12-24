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

from src.memory import branches
from src.memory.models import ChatKey, ColdStorage, Conversation, EpisodicMemory
from src.memory.source import source_units
from src.services import attachments, chats
from src.services.chat_memory import new_chat_scope
from src.services.errors import ValidationError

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


def _answer_at(db, key: ChatKey) -> str:
    """What was answered to the message a chat is named after; for one whose exchange is not known, the chat's last answer."""
    turn = db.get(EpisodicMemory, key.message_id) if key.message_id else None
    if turn is None:
        turn = (db.query(EpisodicMemory).filter_by(conversation_id=key.conversation_id)
                .order_by(EpisodicMemory.timestamp.desc()).first())
    return next((u.text for u in source_units(turn) if u.role == "assistant"), "") if turn else ""


def _recognised(db, request: ChatRequest, among=None) -> tuple[Optional[ChatKey], bool]:
    """Where these earlier questions were asked, and whether the answer replied to is the one given there. *among*: only these conversations.
    Two that opened alike are told apart by that answer."""
    if not request.before:
        return None, False
    query = db.query(ChatKey).filter(ChatKey.key == key_of(request.before))
    if among is not None:
        query = query.filter(ChatKey.conversation_id.in_(among))
    rows, said = query.order_by(ChatKey.created_at.desc()).limit(20).all(), _squeeze(request.last_answer)
    same = [k for k in rows if said and _squeeze(_answer_at(db, k)) == said]
    return next(iter(same or rows), None), bool(same)


def _instead_of(db, conv: Conversation, request: ChatRequest) -> Optional[uuid.UUID]:
    """The kept message this one takes the place of: another was sent after the same earlier questions, and answered."""
    if not request.before:                       # an app that sends only the newest message looks like this at every message
        return None
    keys = db.query(ChatKey.message_id).filter(ChatKey.conversation_id == conv.id, ChatKey.after == key_of(request.before), ChatKey.message_id.isnot(None)).order_by(ChatKey.created_at)
    return next((k.message_id for k in keys if db.get(EpisodicMemory, k.message_id) or db.get(ColdStorage, k.message_id)), None)


def resolve(db, headers, request: ChatRequest, message_id=None, instead_of=None) -> Conversation:
    """The conversation of this request, made if it is new, and ready to be recognised at the next message.

    A message sent in the place of an earlier one (edited, or answered again) goes to a new version of its chat. An app says so with *instead_of*, the
    id of that message; for one that sends the whole chat every time it is seen from the chat itself. *message_id*: the exchange this will become.
    """
    chat_id = named(headers)
    conv = db.query(Conversation).filter_by(id=chat_id).first() if chat_id else None
    if instead_of:
        if conv is None:
            raise ValidationError("instead_of needs the chat the message is in (X-ICE-Conversation-ID)")
        conv = chats.branch(db, conv.id, instead_of=instead_of)
    elif conv is not None or not chat_id:
        key, _ = _recognised(db, request, branches.versions(db, [conv.id]) if conv is not None else None)
        conv = db.get(Conversation, key.conversation_id) if key else conv
        if conv is not None and (earlier := _instead_of(db, conv, request)):
            conv = chats.branch(db, conv.id, instead_of=earlier)
    else:                                        # a chat with a name of its own that begins like one ICE knows, to the letter: a copy the app made of it
        key, exactly = _recognised(db, request)
        if exactly and key.message_id and db.get(EpisodicMemory, key.message_id):
            conv = chats.branch(db, key.conversation_id, after=key.message_id, new_chat=True, new_id=chat_id)
    if conv is None:
        conv = Conversation(id=chat_id or uuid.uuid4(), memory_scope_type=new_chat_scope())
        db.add(conv)
        db.flush()
        if request.before and not chat_id:       # a chat begun elsewhere: remembered from here on
            logger.info("chat_started_elsewhere", conversation_id=str(conv.id), earlier_questions=len(request.before))
    if not conv.title:
        conv.title = _squeeze(request.message)[:80] or None
    becomes(db, conv.id, request, message_id)
    return conv


def becomes(db, conversation_id, request: ChatRequest, message_id) -> None:
    """Name the chat after this message too, and say which exchange the message becomes."""
    key = key_of([*request.before, request.message])
    row = db.query(ChatKey).filter_by(key=key, conversation_id=conversation_id).first()
    if row is None:
        db.add(ChatKey(key=key, conversation_id=conversation_id, after=key_of(request.before), message_id=message_id))
    elif message_id:
        row.message_id, row.after = message_id, key_of(request.before)
    db.commit()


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
