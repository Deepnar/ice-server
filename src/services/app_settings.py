"""The settings a person may change from an app. Everything else stays in the .env file.

A change holds at once and after a restart: it is kept with the memories (store_meta) and wins over .env. Only settings that are read each time they are
used are here, and none that opens ICE to others or can make its memories unreadable.
"""
import structlog
from typing import Literal, get_args, get_origin

from pydantic import TypeAdapter
from pydantic import ValidationError as Invalid

from src.api.config import Settings, settings
from src.memory.store_meta import get_meta, set_meta
from src.services.errors import NotFoundError, ValidationError
from src.workers import hours

logger = structlog.get_logger("ice.services.settings")
KEY = "app_settings"

# name: (what it does, lowest, highest)
CHANGEABLE = {
    "context_budget_max": ("The most memory an answer may be given, in tokens. More finds more, and answers begin later.", 2_000, 40_000),
    "session_gap_minutes": ("Minutes of silence after which a chat counts as a new sitting.", 5, 1_440),
    "new_chats_use": ("What a new chat remembers from the others until you choose for that chat: everything, this_chat (only itself), private (nothing, and nothing is learned from it).", None, None),
    "answer_model": ("The model that answers when the app leaves the choice to ICE. Empty: ICE chooses among those in Ollama. A model of an online provider is asked over the internet.", None, None),
    "answer_thinking": ("Let models in Ollama that think first do so before they answer. Without it answers begin much sooner; hard questions may be answered less well.", None, None),
    "reading_model": ("The model in Ollama that puts pictures, scanned pages, sound and video into words. Empty: the background model, when it can see and hear (gemma4:e4b can).", None, None),
    "background_hours": ("When ICE may learn from your chats: empty for whenever it is quiet, or hours like 22:00-07:00 Asia/Kolkata.", None, None),
    "foreground_read_timeout_seconds": ("Seconds to wait for the model before trying the fallback model.", 10, 3_600),
    "memory_fading_enabled": ("Old exchanges lose strength and are put away. Off, because ICE found less with it.", None, None),
    "conversation_notes_enabled": ("Keep a running summary of long chats. Off, because it did not improve answers.", None, None),
    "procedural_memory_enabled": ("Notice habits in how you work. Off, because it did not improve answers.", None, None),
}
_FROM_FILE = {name: getattr(settings, name) for name in CHANGEABLE}


def _checked(name: str, value):
    if name not in CHANGEABLE:
        raise NotFoundError(f"There is no setting {name!r} that an app may change.")
    kind = Settings.model_fields[name].annotation
    _, low, high = CHANGEABLE[name]
    try:
        value = TypeAdapter(kind).validate_python(value, strict=kind is bool)
    except Invalid:
        if get_origin(kind) is Literal:
            raise ValidationError(f"{name} is one of: {', '.join(get_args(kind))}.") from None
        raise ValidationError(f"{name} takes a {'yes or no (true, false)' if kind is bool else 'text' if kind is str else 'number'}.") from None
    if name == "background_hours":
        try:
            hours.read(value)
        except ValueError as exc:
            raise ValidationError(str(exc)) from None
    if low is not None and not low <= value <= high:
        raise ValidationError(f"{name} must be between {low} and {high}.")
    return value


def describe() -> list[dict]:
    return [{"name": name, "value": getattr(settings, name), "default": _FROM_FILE[name], "about": about,
             "type": "choice" if get_origin(Settings.model_fields[name].annotation) is Literal
             else {bool: "boolean", str: "text"}.get(Settings.model_fields[name].annotation, "number"), "lowest": low, "highest": high,
             "choices": list(get_args(Settings.model_fields[name].annotation)) or None}
            for name, (about, low, high) in CHANGEABLE.items()]


def change(db, name: str, value) -> dict:
    """*value* None puts the setting back to what .env or ICE itself says."""
    value = _checked(name, _FROM_FILE.get(name) if value is None else value)
    kept = dict(get_meta(db, KEY) or {})
    if value == _FROM_FILE[name]:
        kept.pop(name, None)
    else:
        kept[name] = value
    set_meta(db, KEY, kept)
    db.commit()
    setattr(settings, name, value)
    logger.info("setting_changed", name=name, value=value)
    return next(s for s in describe() if s["name"] == name)


def load(db) -> None:
    """At start: what was changed before. One that no longer fits is left out and said."""
    for name, value in (get_meta(db, KEY) or {}).items():
        try:
            setattr(settings, name, _checked(name, value))
        except (NotFoundError, ValidationError) as exc:
            logger.warning("kept_setting_ignored", name=name, reason=str(exc))
