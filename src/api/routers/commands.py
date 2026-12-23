"""The commands an app shows in its menu and runs: the same as typed in a chat."""
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from src.api import chat_commands
from src.api.db import get_db
from src.api.routers.adapter import service_errors
from src.services import chat_memory
from src.services.errors import ValidationError
from src.services.scoping import resolve_retrieval_scope

router = APIRouter(prefix="/commands", tags=["app"])


class Typed(BaseModel):
    chat_id: str = Field(min_length=1)
    text: str = Field(min_length=1)                  # as it would be typed: "/tasks buy felt"


@router.get("")
def commands(chat_id: str = "", db: Session = Depends(get_db)):
    with service_errors():
        return chat_commands.listed(db, chat_memory.find(db, chat_id) if chat_id else None)


@router.get("/{name}/choices")
def choices(name: str, chat_id: str = "", typed: str = "", db: Session = Depends(get_db)):
    with service_errors():
        return chat_commands.choices(db, name, chat_memory.find(db, chat_id) if chat_id else None, typed)


@router.post("")
def run(body: Typed, db: Session = Depends(get_db)):
    with service_errors():
        if not chat_commands.is_command(body.text):
            raise ValidationError("A command begins with / and its name.")
        conv = chat_memory.find(db, body.chat_id, make=True)
        db.commit()
        return chat_commands.try_handle(db, None, conv, body.text, resolve_retrieval_scope(db, conv))
