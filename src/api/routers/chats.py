"""/chats: the list of chats, their messages, names and search. What a chat may remember. Deleting is under /user-control."""
from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.api import client_chat, stopping
from src.api.db import get_db
from src.api.routers.adapter import service_errors
from src.services import chat_memory, chats, clusters

router = APIRouter(prefix="/chats", tags=["chats"])


class Name(BaseModel):
    title: str


class LeaveOut(BaseModel):
    chats: Optional[list[str]] = None
    subjects: Optional[list[str]] = None


class Memory(BaseModel):
    """Only what is given changes; an empty list clears."""
    uses: Optional[str] = None               # everything | project | chosen | this_chat | private
    project: Optional[str] = None            # its id or name; "" takes the chat out
    chats: Optional[list[str]] = None        # what a "chosen" chat uses besides itself
    subjects: Optional[list[str]] = None     # only these subjects
    leave_out: Optional[LeaveOut] = None     # never these, whatever it uses
    used_elsewhere: Optional[bool] = None    # may other chats use this one


@router.get("")
def list_chats(limit: int = 50, offset: int = 0, search: str = "", db: Session = Depends(get_db)):
    with service_errors():
        return chats.list_chats(db, limit, offset, search)


@router.get("/subjects")
def subjects(search: str = "", chat_id: str = "", limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    with service_errors():
        return clusters.list_subjects(db, search, chat_id, limit, offset)


@router.get("/{chat_id}/memory")
def memory(chat_id: str, db: Session = Depends(get_db)):
    with service_errors():
        return chat_memory.get(db, chat_id)


@router.put("/{chat_id}/memory")
def choose_memory(chat_id: str, body: Memory, db: Session = Depends(get_db)):
    left = body.leave_out or LeaveOut()
    with service_errors():
        return chat_memory.choose(db, chat_id, use=body.uses, project=body.project, chats=body.chats, subjects=body.subjects,
                                  leave_out_chats=left.chats, leave_out_subjects=left.subjects, used_elsewhere=body.used_elsewhere)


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
