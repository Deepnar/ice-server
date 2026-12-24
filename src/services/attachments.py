"""Files sent with a message: pictures the answering model sees itself, sound it is given as text, documents that go the documents' way.

A picture is shown to the model, and after the answer a model on this computer writes down what it shows. Those words are searched and learned from like the
rest of the exchange, but as something a file says, never as something the person said. The picture is kept too, so that it can be looked at again later.
"""
import base64
import binascii
import os
import re
import uuid
from dataclasses import dataclass, field

import structlog

from src.api.config import settings
from src.ingestion import media
from src.memory.branches import said_in, with_beginnings
from src.memory.models import Attachment, EpisodicMemory
from src.memory.source import chat_provenance, exchange_text, source_units
from src.memory.tokens import picture_tokens
from src.services.errors import NotFoundError, ValidationError

logger = structlog.get_logger("ice.services.attachments")
SOUND_ENDINGS = {"mpeg": ".mp3", "mp3": ".mp3", "wav": ".wav", "x-wav": ".wav", "mp4": ".m4a", "x-m4a": ".m4a", "ogg": ".ogg", "webm": ".weba", "flac": ".flac", "aac": ".aac"}


@dataclass
class Sent:
    kind: str                                    # picture | sound | document
    name: str
    data: bytes = field(repr=False)
    mime: str = ""
    width: int = 0
    height: int = 0
    says: str = ""                               # known already, when it had to be read before the answer
    when: str = ""                               # an earlier one: the day it was sent

    @property
    def tokens(self) -> int:
        return picture_tokens(self.width, self.height) if self.kind == "picture" else 0


# ── what came with the message ──────────────────────────────────────────────
def _raw(part: dict) -> tuple[str, str, str] | None:
    """(name, kind of file, base64) of one part of a message, in the forms apps use: OpenAI's, Anthropic's and the agents' (ACP, MCP, Pi)."""
    kind = part.get("type")
    if kind in ("image_url", "input_image"):
        url = part.get("image_url")
        url = url.get("url") if isinstance(url, dict) else url
        return part.get("name") or "picture", "image", url or ""
    if kind == "input_audio":
        sound = part.get("input_audio") or {}
        return part.get("name") or "sound", f"audio/{sound.get('format') or 'wav'}", sound.get("data") or ""
    if kind in ("image", "audio"):
        source = part.get("source") if isinstance(part.get("source"), dict) else part
        return part.get("name") or ("picture" if kind == "image" else "sound"), source.get("mimeType") or source.get("media_type") or kind, source.get("data") or source.get("url") or ""
    if kind in ("file", "input_file"):
        file = part.get("file") if isinstance(part.get("file"), dict) else part
        return file.get("filename") or file.get("name") or "file", file.get("mimeType") or "", file.get("file_data") or file.get("data") or ""
    return None


def names(content) -> list[str]:
    """The files of one message by name, without opening them."""
    return [found[0] for p in content if isinstance(p, dict) and (found := _raw(p))] if isinstance(content, list) else []


def opened(content) -> list[Sent]:
    """The files of a message, checked and made small. Raises ValidationError with what to do instead."""
    out = []
    for name, mime, text in [found for p in content if isinstance(p, dict) and (found := _raw(p))] if isinstance(content, list) else []:
        name = re.sub(r"[\x00-\x1f\[\]]", "", re.split(r"[\\/]", name)[-1])[:120] or "file"
        if re.match(r"https?:", text):
            raise ValidationError(f"ICE does not fetch files from web addresses. Send {name} itself.")
        if text.startswith("data:"):
            head, _, text = text.partition(",")
            mime = head[5:].split(";")[0] or mime
        if len(text) * 3 // 4 > settings.chat_file_max_mb * 1_000_000:
            raise ValidationError(f"{name} is larger than {settings.chat_file_max_mb} MB (chat_file_max_mb). Send it as a document: POST /upload/document.")
        try:
            data = base64.b64decode(re.sub(r"\s", "", text), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValidationError(f"{name} did not arrive whole: it is not base64.") from exc
        if not data:
            raise ValidationError(f"{name} is empty.")
        ending = os.path.splitext(name)[1].lower()
        if mime.startswith("image") or ending in media.PICTURES:
            out.append(picture(name, data))
        elif mime.startswith("audio") or ending in media.SOUNDS:
            out.append(Sent("sound", name if ending else name + SOUND_ENDINGS.get(mime.split("/")[-1], ".wav"), data, mime if "/" in mime else "audio/wav"))
        else:
            out.append(Sent("document", name, data, mime))
    if len(out) > settings.pictures_per_message:
        raise ValidationError(f"At most {settings.pictures_per_message} files go with one message (pictures_per_message).")
    return out


def picture(name: str, data: bytes) -> Sent:
    try:
        seen = media.open_picture(data)
    except media.CannotRead as exc:
        raise ValidationError(f"{name}: {exc}") from exc
    small = media.packed(seen)
    width, height = media.open_picture(small).size
    return Sent("picture", name, small, "image/jpeg", width, height)


def read(file) -> str:
    """What a picture shows or a sound says, in words. *file*: one just sent, or a kept one."""
    if file.kind == "picture":
        return media.describe(media.open_picture(bytes(file.data)))

    def listen(path: str) -> str:
        said, whole = [], media.length(path) or media.SPOKEN_PART
        for start in range(0, int(whole) + 1, media.SPOKEN_PART):
            said += media.spoken(path, start)
        return media.as_said(said) if len(said) > 1 else said[0]["text"] if said else "(nothing is said in it)"
    return media.with_file(bytes(file.data), os.path.splitext(file.name)[1] or ".wav", listen)


def as_text(files) -> str:
    """What files show or say, as it stands in an exchange. No empty lines: those part the speakers there."""
    return "\n".join(f"[{f.kind.capitalize()}: {f.name}]" + ("" if f.kind == "document" else "\n" + re.sub(r"[ \t]*\n\s*", "\n", f.says).strip())
                     for f in files if f.says or f.kind == "document")


# ── shown to the model ──────────────────────────────────────────────────────
def with_pictures(messages: list, pictures: list[Sent]) -> list:
    """The same prompt with pictures beside the last message, and which is which when it is not plain."""
    if not pictures:
        return messages
    *before, last = messages
    text = last["content"]
    if len(pictures) > 1 or pictures[0].when:
        text += "\n\n(The pictures, in order: " + "; ".join(f"{n}. {p.name}, {'sent ' + p.when if p.when else 'sent with this message'}" for n, p in enumerate(pictures, 1)) + ")"
    return [*before, {**last, "content": [{"type": "text", "text": text}, *({"type": "image_url", "image_url": {"url": media.data_url(p.data)}} for p in pictures)]}]


def earlier(db, conversation_id, memories: list, room: int, private: bool = False) -> list[Sent]:
    """Pictures from before that belong to this message: those of the best memories it is given, and the last of this chat. Newest last."""
    if not settings.pictures_from_before:
        return []
    used = [m["message"] for f in sorted(memories, key=lambda m: m["place"])[:3] for m in f["said_in"][:1]]
    recent = [r.id for r in db.query(EpisodicMemory.id).filter(said_in(db, conversation_id)).order_by(EpisodicMemory.timestamp.desc()).limit(4)]
    query = db.query(Attachment).filter(Attachment.kind == "picture", Attachment.message_id.in_([*map(uuid.UUID, used), *recent]))
    if private:
        query = query.filter(Attachment.conversation_id.in_(with_beginnings(db, [conversation_id])))
    order = {str(i): n for n, i in enumerate([*map(str, recent), *used])}
    out = []
    for row in sorted(query.all(), key=lambda a: (order[str(a.message_id)], a.position)):
        sent = Sent("picture", row.name, bytes(row.data), row.mime, row.width, row.height, row.says or "", f"{row.created_at:%-d %B %Y}")
        if len(out) < settings.pictures_from_before and sent.tokens <= room:
            out.append(sent)
            room -= sent.tokens
    return out[::-1]


# ── kept ────────────────────────────────────────────────────────────────────
def keep(db, turn, files: list[Sent]) -> None:
    """Beside its exchange, in the caller's transaction."""
    for n, f in enumerate(f for f in files if f.kind != "document"):
        db.add(Attachment(id=uuid.uuid5(turn.id, str(n)), conversation_id=turn.conversation_id, message_id=turn.id, position=n, kind=f.kind, name=f.name, mime=f.mime,
                          data=f.data, width=f.width or None, height=f.height or None, says=f.says or None))


def learn(db, turn, embedder) -> str:
    """Write what the files of an exchange show into the exchange, once, before anything is learned from it. Returns those words."""
    files = db.query(Attachment).filter_by(message_id=turn.id).order_by(Attachment.position).all()
    if not files:
        return ""
    for file in files:
        if file.says is None:
            try:
                file.says = read(file)
            except media.CannotRead as exc:      # no model here can: said, and the exchange goes on without it
                logger.warning("file_not_read", kind=file.kind, reason=str(exc))
                file.says = ""
            db.commit()
    seen = as_text(files)
    said = {u.role: u.text for u in source_units(turn)}
    named = said.get("document", "")             # a document sent with it, or this was done before
    if seen and seen not in named and "user" in said:
        seen = "\n".join(filter(None, [named, seen]))
        turn.raw_text = exchange_text(said["user"], said.get("assistant", ""), seen)
        turn.source_spans = chat_provenance(said["user"], said.get("assistant", ""), seen)
        vector = embedder.encode(f"{said['user']}\n{seen}", convert_to_tensor=False)
        turn.embedding = vector.tolist() if hasattr(vector, "tolist") else list(vector)
        db.commit()
        logger.info("files_read", files=len(files), characters=len(seen))
    return seen


def forget(db, message_ids) -> None:
    db.query(Attachment).filter(Attachment.message_id.in_(list(message_ids))).delete(synchronize_session=False)


def of(db, message_ids) -> dict:
    """{exchange: its files} without the files themselves, for an app to show."""
    out = {}
    for a in db.query(Attachment.id, Attachment.message_id, Attachment.kind, Attachment.name, Attachment.mime, Attachment.width, Attachment.height, Attachment.says).filter(
            Attachment.message_id.in_([uuid.UUID(str(i)) for i in message_ids])).order_by(Attachment.position):
        out.setdefault(str(a.message_id), []).append(dict(id=str(a.id), kind=a.kind, name=a.name, mime=a.mime, width=a.width, height=a.height, says=a.says))
    return out


def one(db, attachment_id: str) -> Attachment:
    try:
        row = db.get(Attachment, uuid.UUID(attachment_id))
    except ValueError:
        row = None
    if row is None:
        raise NotFoundError("There is no such file.")
    return row
