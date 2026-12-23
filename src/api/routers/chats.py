"""/chats: the list of chats, their messages, names and search. Deleting and scope are under /user-control."""
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.api import client_chat, stopping
from src.api.db import get_db
from src.api.routers.adapter import service_errors
from src.services import chats

router = APIRouter(prefix="/chats", tags=["chats"])


class Name(BaseModel):
    title: str


@router.get("")
def list_chats(limit: int = 50, offset: int = 0, search: str = "", db: Session = Depends(get_db)):
    with service_errors():
        return chats.list_chats(db, limit, offset, search)


@router.get("/{chat_id}")
def chat(chat_id: str, limit: int = 100, before: str = "", db: Session = Depends(get_db)):
    with service_errors():
        return chats.chat_messages(db, chat_id, limit, before)


@router.post("/{chat_id}/stop")
async def stop(chat_id: str):
    """Stop the answer being written in this chat; what is written so far is kept. `stopped` is false when there is none."""
    return {"stopped": stopping.stop(client_chat.named({"X-ICE-Conversation-ID": chat_id}))}


@router.put("/{chat_id}/title")
def rename(chat_id: str, body: Name, db: Session = Depends(get_db)):
    with service_errors():
        return chats.rename_chat(db, chat_id, body.title)
