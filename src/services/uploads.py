"""Files an app sends. Each is kept beside ICE's data under a folder of its own: a document or an import is read again if ICE restarts half way."""
import os
import re
import shutil
import time
import uuid
from pathlib import Path

from src.api.config import settings
from src.paths import resolve
from src.services.errors import ValidationError

FOLDER = Path(os.environ["ICE_DATA"]) / "uploads" if os.environ.get("ICE_DATA") else Path(resolve("uploads"))


async def keep(filename: str, chunks) -> str:
    """Write the file and return its path. The name is only a name: no folder in it is followed."""
    name = re.sub(r"[\x00-\x1f]", "", re.split(r"[\\/]", filename or "")[-1]).strip().lstrip(".")
    if not name:
        raise ValidationError("Give the file's name, with its ending (filename=notes.pdf).")
    stem, ending = os.path.splitext(name)
    folder = FOLDER / uuid.uuid4().hex
    folder.mkdir(parents=True, mode=0o700)
    path, size = folder / (stem[:80] + ending[:20]), 0
    try:
        with open(path, "wb") as file:
            async for chunk in chunks:
                size += len(chunk)
                if size > settings.upload_max_mb * 1_000_000:
                    raise ValidationError(f"The file is larger than {settings.upload_max_mb} MB (upload_max_mb).")
                file.write(chunk)
        if not size:
            raise ValidationError("The file is empty.")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        raise
    return str(path)


def forget(path: str | None) -> None:
    """Remove a file an app sent. A file of the person's own, anywhere else, is never touched."""
    if path and Path(path).parent.parent == FOLDER:
        shutil.rmtree(Path(path).parent, ignore_errors=True)


def forget_unused(db) -> None:
    """Sent files that no document and no unfinished import still reads, a day after they came."""
    from src.memory.models import Document, ImportRun
    if not FOLDER.is_dir():
        return
    needed = {p for (p,) in db.query(Document.source_path)} | {p for (p,) in db.query(ImportRun.source_path).filter(ImportRun.status == "running")}
    for folder in FOLDER.iterdir():
        if time.time() - folder.stat().st_mtime > 86_400 and not any(str(f) in needed for f in folder.iterdir()):
            shutil.rmtree(folder, ignore_errors=True)
