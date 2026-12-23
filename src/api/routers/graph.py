"""/graph: the people, places and things ICE knows, how they hang together, and putting them right."""
from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from src.api.db import get_db
from src.api.routers.adapter import service_errors
from src.memory import embedder
from src.services import entities

router = APIRouter(prefix="/graph", tags=["graph"])


class Change(BaseModel):
    name: Optional[str] = None
    note: Optional[str] = None


class Into(BaseModel):
    into: str


class Split(BaseModel):
    merge: str


@router.get("")
def picture(around: str = "", limit: int = 60, db: Session = Depends(get_db)):
    with service_errors():
        return entities.picture(db, around, limit)


@router.get("/entities")
def list_entities(search: str = "", limit: int = 50, offset: int = 0, db: Session = Depends(get_db)):
    with service_errors():
        return entities.list_entities(db, search, limit, offset)


@router.get("/entities/{entity_id}")
def entity(entity_id: str, db: Session = Depends(get_db)):
    with service_errors():
        return entities.one_entity(db, entity_id)


@router.put("/entities/{entity_id}")
def change(entity_id: str, body: Change, db: Session = Depends(get_db)):
    with service_errors():
        return entities.change_entity(db, entity_id, embedder.get_embedder(), name=body.name, note=body.note)


@router.post("/entities/{entity_id}/merge")
def merge(entity_id: str, body: Into, db: Session = Depends(get_db)):
    with service_errors():
        return entities.merge(db, entity_id, body.into)


@router.post("/entities/{entity_id}/split")
def split(entity_id: str, body: Split, db: Session = Depends(get_db)):
    with service_errors():
        return entities.split(db, entity_id, body.merge)
