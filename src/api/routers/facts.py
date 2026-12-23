"""/facts: what ICE believes, where each fact came from, and correcting, removing or putting one back."""
from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.api.db import get_db
from src.api.routers.adapter import service_errors
from src.memory import embedder
from src.services import facts

router = APIRouter(prefix="/facts", tags=["facts"])


class Wording(BaseModel):
    text: str


@router.get("")
def list_facts(search: str = "", chat_id: str = "", state: str = "current", limit: int = 50, offset: int = 0, entity_id: str = "",
               db: Session = Depends(get_db)):
    with service_errors():
        return facts.list_facts(db, search, chat_id, state, limit, offset, entity_id)


@router.get("/{fact_id}")
def fact(fact_id: str, db: Session = Depends(get_db)):
    with service_errors():
        return facts.one_fact(db, fact_id)


@router.put("/{fact_id}")
def correct(fact_id: str, body: Wording, db: Session = Depends(get_db)):
    with service_errors():
        return facts.correct_fact(db, fact_id, body.text, embedder.get_embedder())


@router.delete("/{fact_id}")
def remove(fact_id: str, db: Session = Depends(get_db)):
    with service_errors():
        return facts.remove_fact(db, fact_id)


@router.post("/{fact_id}/restore")
def put_back(fact_id: str, db: Session = Depends(get_db)):
    with service_errors():
        return facts.put_back(db, fact_id)
