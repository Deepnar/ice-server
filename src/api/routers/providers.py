"""Other places a model can answer from: online services with the person's own key, other servers at home."""
from typing import Optional

from fastapi import APIRouter, Depends
from pydantic import BaseModel, SecretStr
from sqlalchemy.orm import Session

from src.api.db import get_db
from src.api.routers.adapter import service_errors
from src.services import providers

router = APIRouter(prefix="/providers", tags=["models"])


class New(BaseModel):
    url: str = ""                              # an address, or the name of a known service
    name: str = ""
    key: SecretStr = SecretStr("")
    memories: bool = True                      # false: it is sent this chat alone, never what other chats hold


class Changes(BaseModel):
    """Only what is given changes."""
    url: Optional[str] = None
    key: Optional[SecretStr] = None
    memories: Optional[bool] = None
    only: Optional[list[str]] = None           # show only these models; empty shows all
    windows: Optional[dict[str, int]] = None   # how much a model holds, where its server does not say


@router.get("")
def listed(db: Session = Depends(get_db)):
    return providers.listed(db)


@router.get("/suggestions")
def suggestions():
    return providers.suggestions()


@router.post("")
def add(body: New, db: Session = Depends(get_db)):
    with service_errors():
        return providers.add(db, body.url, body.name, body.key.get_secret_value(), body.memories)


@router.put("/{name}")
def change(name: str, body: Changes, db: Session = Depends(get_db)):
    with service_errors():
        return providers.change(db, name, url=body.url, key=None if body.key is None else body.key.get_secret_value(), memories=body.memories,
                                only=body.only, windows=body.windows)


@router.post("/{name}/refresh")
def refresh(name: str, db: Session = Depends(get_db)):
    with service_errors():
        return providers.refresh(db, name)


@router.delete("/{name}")
def remove(name: str, db: Session = Depends(get_db)):
    with service_errors():
        return providers.remove(db, name)
