"""What this ICE has and what is missing: `ice doctor`, `/doctor`, and the first thing the installer looks at.

Each check says what is wrong and what to do about it, in words for someone who did not build ICE.
"""
import httpx
from sqlalchemy import text

from src.api.config import settings
from src.api.db import engine
from src.ingestion import media
from src.paths import resolve
from src.services.errors import ValidationError
from src.setup_models import MODELS, cached

GB = 1024 ** 3


def _row(name, ok, found, do=""):
    return dict(name=name, ok=ok, found=found, **({} if ok else {"do": do}))


def _database():
    from alembic.config import Config
    from alembic.script import ScriptDirectory
    try:
        with engine.connect() as c:
            at = c.execute(text("SELECT version_num FROM alembic_version")).scalar()
            waiting = c.execute(text("SELECT count(*) FROM episodic_memory WHERE lossless_flag IS NULL AND NOT is_private")).scalar()
    except Exception as exc:  # noqa: BLE001 — whatever it is, the person needs to know which part failed
        return [_row("database", False, f"cannot be read ({type(exc).__name__})", "run `ice start`; if it stays, `ice logs db`")]
    head = ScriptDirectory.from_config(Config(str(resolve("alembic.ini")))).get_current_head()
    return [_row("database", at == head, "ready" if at == head else f"at step {at}, ICE expects {head}", "run `ice update`"),
            _row("exchanges waiting to be processed", True, str(waiting))]


def _card():
    import torch
    if not torch.cuda.is_available():
        return _row("graphics card", False, "no NVIDIA card can be used", "ICE needs an NVIDIA card. If there is one: install its driver and the "
                    "NVIDIA Container Toolkit, then restart Docker")
    size = torch.cuda.get_device_properties(0).total_memory / GB
    return _row("graphics card", size >= 11.5, f"{torch.cuda.get_device_name(0)}, {size:.0f} GB",
                "12 GB is the least that holds ICE's own models beside a background model")


def _ollama():
    try:
        tags = httpx.get(f"{settings.ollama_base_url}/api/tags", timeout=5).raise_for_status().json()["models"]
    except Exception:  # noqa: BLE001
        return [_row("Ollama", False, f"does not answer at {settings.ollama_base_url}", "start it (`ollama serve`); it must listen beyond "
                     "localhost for ICE in Docker to reach it: OLLAMA_HOST=0.0.0.0")]
    have = {m["name"] for m in tags} | {m["name"].removesuffix(":latest") for m in tags}
    rows = [_row("Ollama", True, f"{len(tags)} models")]
    for role, name in (("background model", settings.background_model_name), ("answering model", settings.default_fallback_model)):
        rows.append(_row(role, name in have, name if name in have else f"{name} is not installed", f"ollama pull {name}"))
    for what, ability in (("pictures and scans", "vision"), ("sound and video", "audio")):
        try:
            rows.append(_row(what, True, f"read by {media.reader(ability)}"))
        except media.CannotRead as exc:
            rows.append(_row(what, False, str(exc), "ollama pull gemma4:e4b, then set reading_model to it"))
    return rows


def _providers():
    from src.api.db import SessionLocal
    from src.services import providers
    rows = []
    with SessionLocal() as db:
        for p in providers.listed(db):
            try:
                providers.look(p["url"], providers._key(db, p["name"]), timeout=4.0)
                rows.append(_row(p["name"], not p["key_missing"], f"{p['where']}, {len(p['models'])} models" if not p["key_missing"] else "its key is missing", "add its key again"))
            except ValidationError as exc:
                rows.append(_row(p["name"], False, str(exc), "check its address and key, or remove it"))
    return rows


def check() -> dict:
    missing = [m for m in MODELS if not cached(*m)]
    rows = [*_database(), _card(), *_ollama(), *_providers(),
            _row("ICE's own models", not missing, "on disk" if not missing else "missing: " + ", ".join(m[0] for m in missing), "run `ice update`")]
    return dict(ok=all(r["ok"] for r in rows), checks=rows)
