"""What an app needs beside chats: settings, sending files, and taking every memory along."""
import asyncio
import shutil
import tempfile
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel
from sqlalchemy.orm import Session
from starlette.background import BackgroundTask

from src.api.core import get_core
from src.api.db import get_db
from src.api.routers.adapter import service_errors
from src.services import app_settings, documents, ingestion, uploads

router = APIRouter(tags=["app"])


class Value(BaseModel):
    value: bool | int | float | str | None = None


def _core():
    core = get_core()
    return dict(runtime=core.runtime if core is not None else None, classifier=core.classifier if core is not None else None)


@router.get("/settings")
def read_settings():
    return app_settings.describe()


@router.put("/settings/{name}")
def change_setting(name: str, body: Value, db: Session = Depends(get_db)):
    with service_errors():
        return app_settings.change(db, name, body.value)


@router.get("/background")
async def background():
    """What ICE does by itself: running now, waiting, and the regular jobs with their last and next run."""
    runtime = _core()["runtime"]
    return {"state": "off"} if runtime is None else await asyncio.to_thread(runtime.status)


@router.post("/background/run")
async def run_background_now():
    """Do what is waiting now, also outside the chosen hours. `waiting` is how much there was."""
    runtime = _core()["runtime"]
    return {"waiting": 0 if runtime is None else runtime.run_now()}


@router.post("/upload/document")
async def upload_document(request: Request, filename: str, conversation_id: str | None = None, kind: str | None = None,
                          project_id: str | None = None, db: Session = Depends(get_db)):
    """The body is the file itself."""
    with service_errors():
        path = await uploads.keep(filename, request.stream())
        try:
            done = await asyncio.to_thread(documents.add_document, db, conversation_id=conversation_id, path=path, doc_kind=kind, project_id=project_id, **_core())
        except BaseException:
            uploads.forget(path)
            raise
        if done.get("deduplicated"):
            uploads.forget(path)
        return done


@router.post("/upload/import")
async def upload_import(request: Request, filename: str, policy: str = "hybrid", dry_run: bool = False, db: Session = Depends(get_db)):
    """Chats exported from another assistant; the body is the file itself. With dry_run: what is in it and how long it takes."""
    with service_errors():
        await asyncio.to_thread(uploads.forget_unused, db)
        path = await uploads.keep(filename, request.stream())
        try:
            done = await asyncio.to_thread(ingestion.start_import, db, path, policy, dry_run=dry_run, **_core())
        except BaseException:
            uploads.forget(path)
            raise
        return done         # a tried file stays a day, so the chosen chats can be started from its source_path


@router.get("/export")
def export(db: Session = Depends(get_db)):
    """Every memory in one zip of plain text files, one a table. `ice backup` makes the exact copy that `ice restore` brings back."""
    from src.memory.portability import export_store
    work = Path(tempfile.mkdtemp(prefix="ice-export-"))
    try:
        name = f"ice-memories-{datetime.now():%Y-%m-%d}"
        export_store(db, work / name)
        packed = shutil.make_archive(str(work / name), "zip", work, name)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    return FileResponse(packed, media_type="application/zip", filename=f"{name}.zip", background=BackgroundTask(shutil.rmtree, work, ignore_errors=True))
