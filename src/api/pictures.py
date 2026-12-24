"""Which answering models can see, and a message's files in words for those that cannot."""
import asyncio

import structlog

from src.api.config import settings
from src.ingestion import media
from src.memory.tokens import count
from src.services import attachments, documents, uploads
from src.services.errors import ValidationError

logger = structlog.get_logger("ice.api.pictures")
blind = set()                                    # (address, model) of servers that refused a picture: until ICE starts again, they get words


def sees(model: str, other=None) -> bool | None:
    """Whether the answering model takes pictures. None: its server does not say, so it is tried."""
    if other is not None and not other.native:
        return False if (other.url, other.model) in blind else None
    return "vision" in media.abilities(other.model if other else model, other.url if other else "")


def _beginning(text: str, tokens: int) -> str:
    """As much of a document as fits, up to the end of a line."""
    if count(text) <= tokens:
        return text
    cut = text[:int(len(text) * tokens / count(text))]
    return cut[:cut.rfind("\n") + 1 or None].rstrip() + "\n(Only its beginning is here; the rest is being read into memory.)"


async def _document(db, core, conversation_id, file, room: int) -> str:
    """Taken in the way every document is, and its words for this answer when they are there at once."""
    async def whole():
        yield file.data
    path = await uploads.keep(file.name, whole())
    try:
        kept = await asyncio.to_thread(documents.add_document, db, conversation_id=str(conversation_id), path=path, runtime=core.runtime if core else None,
                                       classifier=core.classifier if core else None, doc_kind="document")
        text = await asyncio.to_thread(documents.words_at_once, path)
    except BaseException:
        uploads.forget(path)
        raise
    if kept.get("deduplicated"):
        uploads.forget(path)
    return f"[Document: {file.name}]\n" + (_beginning(text, room) if text else "(ICE is still reading it, which takes a while for a scan or a recording. Say so; its content can be asked about when that is done.)")


async def prepare_files(db, core, conversation_id, files: list, can_see: bool | None) -> str:
    """What the model is told of the files it is not shown. Raises ValidationError when one can be read by no model here."""
    out, room = [], settings.context_budget_max // 2
    for file in files:
        if file.kind == "document":
            out.append(await _document(db, core, conversation_id, file, room))
        elif file.kind == "sound" or can_see is False:
            try:
                file.says = file.says or await asyncio.to_thread(attachments.read, file)
            except media.CannotRead as exc:
                raise ValidationError(f"{file.name}: {exc}") from exc
            out.append(attachments.as_text([file]))
    if can_see is False and any(f.kind == "picture" for f in files):
        out.append("(You cannot see pictures yourself: a smaller model wrote down what is in them. If the answer needs more than that, say so.)")
    return "\n\n".join(out)
