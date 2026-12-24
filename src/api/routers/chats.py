"""/chats: the list of chats, their messages, names and search. What a chat may remember. Deleting is under /user-control."""
from typing import Optional

from fastapi import APIRouter, Depends, Response
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.api import client_chat, stopping
from src.api.db import get_db
from src.api.routers.adapter import service_errors
from src.services import attachments, chat_memory, chats, clusters, feedback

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


@router.get("/files/{file_id}")
def sent_file(file_id: str, db: Session = Depends(get_db)):
    """A picture or a sound sent in a chat."""
    with service_errors():
        file = attachments.one(db, file_id)
    return Response(bytes(file.data), media_type=file.mime if file.mime.startswith(("image/", "audio/")) else "application/octet-stream",
                    headers={"X-Content-Type-Options": "nosniff", "Cache-Control": "private, max-age=86400"})


class Rating(BaseModel):
    verdict: str                             # good | wrong | changed | none (takes it back)
    note: str = ""                           # what is true instead, or why


@router.get("/ratings")
def ratings(chat_id: str = "", db: Session = Depends(get_db)):
    """What the person said about answers and memories."""
    with service_errors():
        return feedback.listed(db, chat_id)


@router.get("/said-not-true")
def said_not_true(limit: int = 50, db: Session = Depends(get_db)):
    """What ICE took out of use because of something the person wrote; POST /user-control/review-queue/{id}/undo takes it back."""
    with service_errors():
        return feedback.noticed(db, limit)


@router.put("/messages/{message_id}/rating")
def rate(message_id: str, body: Rating, db: Session = Depends(get_db)):
    with service_errors():
        return feedback.rate(db, message_id, body.verdict, body.note)


@router.delete("/{chat_id}/uses/{memory_id}")
def not_here(chat_id: str, memory_id: str, db: Session = Depends(get_db)):
    """Do not use this memory in this chat; other chats still may."""
    with service_errors():
        return feedback.not_here(db, chat_id, memory_id)


@router.put("/{chat_id}/uses/{memory_id}")
def here_again(chat_id: str, memory_id: str, db: Session = Depends(get_db)):
    with service_errors():
        return feedback.not_here(db, chat_id, memory_id, undo=True)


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


class Branch(BaseModel):
    instead_of: Optional[str] = None         # the message another one takes the place of
    after: Optional[str] = None              # or: go on after this message
    new_chat: bool = False                   # a chat of its own; otherwise another version of this chat
    id: Optional[str] = None                 # the app's own id for it, if it has one


@router.post("/{chat_id}/branch")
def branch(chat_id: str, body: Branch, db: Session = Depends(get_db)):
    """Go on from an earlier place in a chat. Sending a message with `instead_of` does this by itself; this is for an app whose own agent answers."""
    with service_errors():
        made = chats.branch(db, client_chat.named({"X-ICE-Conversation-ID": chat_id}), instead_of=body.instead_of, after=body.after, new_chat=body.new_chat,
                            new_id=client_chat.named({"X-ICE-Conversation-ID": body.id}) if body.id else None)
        return chats.chat_messages(db, str(made.id))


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
