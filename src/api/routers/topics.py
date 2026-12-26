"""Topics across all chats: see them, name, join, split and correct them. Choosing them for a chat is PUT /chats/{id}/memory (`subjects`),
for one message `topics` in the chat request. src/services/topics.py."""
from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.api.db import get_db
from src.api.routers.adapter import service_errors
from src.services import topics

router = APIRouter(prefix="/topics", tags=["topics"])


class What(BaseModel):
    """Exchanges one by one, or whole chats."""
    messages: list[str] = []
    chats: list[str] = []


class NewTopic(What):
    name: str
    about: str = ""
    fill: bool = True                        # let ICE look for what was already said that belongs in it


class Change(BaseModel):
    name: Optional[str] = None
    about: Optional[str] = None


class Join(BaseModel):
    topics: list[str]


class Split(What):
    name: str


@router.get("")
def listed(search: str = "", chat_id: str = "", removed: bool = False, limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    with service_errors():
        return topics.listed(db, search, chat_id, removed, limit, offset)


@router.post("")
def make(body: NewTopic, db: Session = Depends(get_db)):
    from src.workers.runtime import get_runtime
    with service_errors():
        made = topics.make(db, body.name, body.about, body.messages, body.chats)
    if body.fill and (runtime := get_runtime()) is not None:
        runtime.enqueue("topic_fill", topic_id=made["id"])
    return made


@router.get("/{topic_id}")
def one(topic_id: str, limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    with service_errors():
        return topics.one(db, topic_id, limit, offset)


@router.patch("/{topic_id}")
def change(topic_id: str, body: Change, db: Session = Depends(get_db)):
    with service_errors():
        return topics.change(db, topic_id, body.name, body.about)


@router.delete("/{topic_id}")
def remove(topic_id: str, db: Session = Depends(get_db)):
    with service_errors():
        return topics.remove(db, topic_id)


@router.post("/{topic_id}/bring-back")
def bring_back(topic_id: str, db: Session = Depends(get_db)):
    with service_errors():
        return topics.bring_back(db, topic_id)


@router.post("/{topic_id}/join")
def join(topic_id: str, body: Join, db: Session = Depends(get_db)):
    """The topics named become part of this one."""
    with service_errors():
        return topics.join(db, topic_id, body.topics)


@router.post("/{topic_id}/part")
def part(topic_id: str, db: Session = Depends(get_db)):
    """On its own again, with what it held."""
    with service_errors():
        return topics.part(db, topic_id)


@router.post("/{topic_id}/split")
def split(topic_id: str, body: Split, db: Session = Depends(get_db)):
    """These leave the topic and make a new one."""
    with service_errors():
        return topics.split(db, topic_id, body.name, body.messages, body.chats)


@router.post("/{topic_id}/put-in")
def put_in(topic_id: str, body: What, db: Session = Depends(get_db)):
    with service_errors():
        return topics.put_in(db, topic_id, body.messages, body.chats)


@router.post("/{topic_id}/take-out")
def take_out(topic_id: str, body: What, db: Session = Depends(get_db)):
    with service_errors():
        return topics.take_out(db, topic_id, body.messages, body.chats)
