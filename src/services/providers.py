"""Other places a model can answer from: an online service with the person's own key, or another server at home (LM Studio, llama.cpp, vLLM, a
second Ollama).

A model there is called "<name>/<its model>", for example openrouter/qwen/qwen3-coder. Name, address and models are kept with the memories. The key is
not: it is in one file that only this user can read, outside the database, models/ and .env, so no backup, export or log can hold it.
ICE never goes online by itself: only a model the person named, in the chat or as the setting answer_model, is asked there.
"""
import fcntl
import ipaddress
import json
import os
import re
import socket
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import urlsplit

import httpx
import structlog
from sqlalchemy.orm import Session

from src.api.config import settings
from src.memory.store_meta import get_meta, set_meta
from src.paths import resolve
from src.services.errors import NotFoundError, ValidationError

logger = structlog.get_logger("ice.services.providers")
KEPT = "providers"
KEYS = Path(os.environ["ICE_DATA"]) / "model_keys.json" if os.environ.get("ICE_DATA") else Path(resolve("model_keys.json"))
HERE, HOME, ONLINE = "this computer", "your network", "online"

# Only a help for typing: any other address that speaks OpenAI's way works as well.
KNOWN = {"openai": "https://api.openai.com/v1", "anthropic": "https://api.anthropic.com/v1", "google": "https://generativelanguage.googleapis.com/v1beta/openai",
         "openrouter": "https://openrouter.ai/api/v1", "groq": "https://api.groq.com/openai/v1", "mistral": "https://api.mistral.ai/v1",
         "deepseek": "https://api.deepseek.com/v1", "xai": "https://api.x.ai/v1", "together": "https://api.together.xyz/v1"}
AT_HOME = {"lm-studio": 1234, "llama-cpp": 8080, "vllm": 8000}
LONG_LIST = {"api.anthropic.com": "?limit=1000"}    # it gives twenty at a time unless asked for more
FRESH = {HERE: 60, HOME: 60, ONLINE: 86_400}      # seconds a list of models is believed: at home models come and go


@dataclass(frozen=True)
class Answerer:
    name: str                                     # as the person sees it
    model: str                                    # as its server knows it
    server: str
    url: str
    native: bool                                  # another Ollama
    where: str
    window: int
    memories: bool                                # may it be sent what other chats hold
    key: str = field(default="", repr=False)


# ── keys ────────────────────────────────────────────────────────────────────
@contextmanager
def _keys(write: bool = False):
    if not write:
        yield json.loads(KEYS.read_text()) if KEYS.exists() else {}
        return
    KEYS.parent.mkdir(parents=True, exist_ok=True)
    with open(os.open(f"{KEYS}.lock", os.O_CREAT | os.O_RDWR, 0o600), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        keys = json.loads(KEYS.read_text()) if KEYS.exists() else {}
        yield keys
        new = f"{KEYS}.new"
        with open(os.open(new, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w") as out:
            json.dump(keys, out)
        os.replace(new, KEYS)


def _place_of_key(db: Session, name: str) -> str:
    return f"{db.get_bind().url.database}/{name}"  # each person has a database of their own


def _key(db: Session, name: str) -> str:
    with _keys() as keys:
        return keys.get(_place_of_key(db, name), "")


def _keep_key(db: Session, name: str, key: str) -> None:
    with _keys(write=True) as keys:
        keys.pop(_place_of_key(db, name), None)
        if key:
            keys[_place_of_key(db, name)] = key


def _clean_key(key: str) -> str:
    key = key.strip()
    if key and not re.fullmatch(r"[\x21-\x7e]+", key):    # a line break in it would put the whole key into an error message
        raise ValidationError("That does not look like a key: it has spaces or unusual characters in it.")
    return key


# ── addresses ───────────────────────────────────────────────────────────────
def where(url: str) -> str:
    """Whether text sent there leaves the computer, or the home. An address that cannot be looked up counts as online."""
    host = urlsplit(url).hostname or ""
    if host == "host.docker.internal":            # this computer, seen from inside the container
        return HERE
    try:
        found = [ipaddress.ip_address(a[4][0].split("%")[0]) for a in socket.getaddrinfo(host, None)]
    except (OSError, ValueError):
        return ONLINE
    if all(a.is_loopback for a in found):
        return HERE
    return ONLINE if any(a.is_global for a in found) else HOME


def _clean_url(url: str) -> str:
    url = KNOWN.get(url.strip().lower(), url.strip()).rstrip("/")
    if not url:
        raise ValidationError("Give the address of the server, or one of: " + ", ".join(KNOWN))
    if "://" not in url:
        url = f"http://{url}" if where(f"http://{url}") != ONLINE else f"https://{url}"
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValidationError("That is not a web address.")
    if parts.username or parts.password or parts.query or parts.fragment:
        raise ValidationError("Give the address alone; the key has its own field.")
    if parts.scheme == "http" and where(url) == ONLINE:
        raise ValidationError("An online address must begin with https, or others could read the key and your messages on the way.")
    if parts.hostname in ("localhost", "127.0.0.1") and urlsplit(settings.ollama_base_url).hostname == "host.docker.internal":
        url = url.replace(parts.hostname, "host.docker.internal", 1)      # inside a container "localhost" is the container; the person means the computer
    for tail in ("/chat/completions", "/models"):
        url = url.removesuffix(tail)
    return url


def _get(url: str, key: str, timeout: float):
    """The JSON there, or the status that came instead (0: nothing answered). Redirects are not followed: the key goes only where the person said."""
    try:
        got = httpx.get(url, headers=headers(key), timeout=timeout)
        return got.json() if got.status_code == 200 else got.status_code
    except ValueError:
        return 404
    except httpx.HTTPError:
        return 0


def headers(key: str) -> dict:
    return {"Authorization": f"Bearer {key}"} if key else {}


def _size(value) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def look(url: str, key: str = "", timeout: float = 8.0) -> dict:
    """What kind of server answers there and which models it has, each with the text it can hold when the server says so."""
    root, at_home = url.removesuffix("/v1"), where(url) != ONLINE
    if at_home:
        tags = _get(f"{root}/api/tags", key, timeout)
        if tags == 0:
            raise ValidationError(f"Nothing answers at {url}. Is it running?")
        if isinstance(tags, dict) and isinstance(tags.get("models"), list):
            return {"url": root, "kind": "ollama", "models": {m["name"]: None for m in tags["models"] if m.get("name")}}
        studio = _get(f"{root}/api/v0/models", key, timeout)
        if isinstance(studio, dict) and isinstance(studio.get("data"), list):
            # One not loaded yet is loaded with a size of the server's own choosing, not with the most it could hold.
            return {"url": f"{root}/v1", "kind": "lm-studio", "models": {
                m["id"]: _size(m.get("loaded_context_length")) or min(_size(m.get("max_context_length")) or settings.unknown_window_home, settings.unknown_window_home)
                for m in studio["data"] if m.get("id") and m.get("type") != "embeddings"}}
    refused = 0
    for base in dict.fromkeys((url, f"{root}/v1")):
        got = _get(f"{base}/models{LONG_LIST.get(urlsplit(url).hostname, '')}", key, timeout)
        if isinstance(got, dict) and isinstance(got.get("data"), list):
            props = _get(f"{root}/props", key, timeout) if at_home else None
            whole = _size((props.get("default_generation_settings") or {}).get("n_ctx")) if isinstance(props, dict) else None
            return {"url": base, "kind": "llama-cpp" if whole else "openai", "models": {
                m["id"]: whole or _size(m.get("context_length")) or _size(m.get("max_model_len")) or _size(m.get("max_input_tokens"))
                for m in got["data"] if m.get("id") and "text" in ((m.get("architecture") or {}).get("output_modalities") or ["text"])}}
        refused = got if got in (401, 403) else refused or (got if isinstance(got, int) else 404)
    if refused in (401, 403):
        raise ValidationError("The key was refused." if key else "This server wants a key.")
    raise ValidationError(f"Nothing answers at {url}." if refused == 0 else f"{url} gives no list of models (it answered {refused}). Is the address right?")


# ── what the person set up ──────────────────────────────────────────────────
def _all(db: Session) -> dict:
    return dict(get_meta(db, KEPT) or {})


def _save(db: Session, kept: dict) -> None:
    set_meta(db, KEPT, kept)
    db.commit()


def _shown(db: Session, name: str, p: dict) -> dict:
    key, place = _key(db, name), where(p["url"])
    models = [{"id": f"{name}/{m}", "window": p["windows"].get(m) or size} for m, size in p["models"].items() if not p["only"] or m in p["only"]]
    return dict(name=name, url=p["url"], kind=p["kind"], where=place, leaves_your_network=place == ONLINE, memories=p["memories"], models=models,
                models_there=len(p["models"]), key=(f"…{key[-4:]}" if len(key) > 12 else "set") if key else None, key_missing=p["needs_key"] and not key,
                key_checked=p["key_checked"])


def listed(db: Session) -> list[dict]:
    return [_shown(db, name, p) for name, p in _all(db).items()]


def suggestions() -> dict:
    """Services one can name instead of typing an address, and servers that answer on this computer now."""
    here = urlsplit(settings.ollama_base_url).hostname or "localhost"
    found = []
    for name, port in AT_HOME.items():
        try:
            got = look(f"http://{here}:{port}", timeout=1.0)
        except ValidationError:
            continue
        found.append(dict(name=got["kind"] if got["kind"] != "openai" else name, url=got["url"], models=len(got["models"])))
    return {"known": KNOWN, "found": found}


def _proven(url: str, key: str, kind: str) -> bool | None:
    """Whether the list was given because of the key. Some services show it to anyone; there the first answer will tell."""
    if not key or kind == "ollama":
        return None
    return not isinstance(_get(f"{url}/models", "", 8.0), dict)


def add(db: Session, url: str, name: str = "", key: str = "", memories: bool = True) -> dict:
    key, asked = _clean_key(key), url.strip().lower()
    url = _clean_url(url)
    there = look(url, key)
    host = urlsplit(url).hostname
    name = name.strip().lower() or next((n for n, u in KNOWN.items() if n == asked or urlsplit(u).hostname == host), None) \
        or (there["kind"] if there["kind"] != "openai" else re.sub(r"[^a-z0-9]+", "-", host).strip("-"))
    if not re.fullmatch(r"[a-z0-9][a-z0-9-]{0,39}", name):
        raise ValidationError("The name may have small letters, digits and dashes.")
    kept = _all(db)
    if name in kept:
        raise ValidationError(f"There is already one called {name}. Give this one another name.")
    from src.model_registry.registry import load_registry
    if any(m.startswith(f"{name}/") for m in load_registry()["models"]):
        raise ValidationError(f"A model in Ollama already begins with {name}/. Give this one another name.")
    kept[name] = dict(there, memories=memories, only=[], windows={}, needs_key=bool(key), key_checked=_proven(there["url"], key, there["kind"]), seen_at=time.time())
    _keep_key(db, name, key)
    _save(db, kept)
    logger.info("provider_added", name=name, kind=there["kind"], where=where(url), models=len(there["models"]))
    return _shown(db, name, kept[name])


def _one(db: Session, name: str) -> tuple[dict, dict]:
    kept = _all(db)
    if name not in kept:
        raise NotFoundError(f"There is no provider called {name}.")
    return kept, kept[name]


def change(db: Session, name: str, *, url: str | None = None, key: str | None = None, memories: bool | None = None,
           only: list[str] | None = None, windows: dict[str, int] | None = None) -> dict:
    """Only what is given changes. A new address needs the key again, so that a key never goes where it was not meant for."""
    kept, p = _one(db, name)
    key = None if key is None else _clean_key(key)
    if url is not None and urlsplit(_clean_url(url))[:2] != urlsplit(p["url"])[:2] and p["needs_key"] and not key:
        raise ValidationError("Give the key again with a new address.")
    if url is not None or key is not None:
        there = look(_clean_url(url or p["url"]), _key(db, name) if key is None else key)
        now = _key(db, name) if key is None else key
        p.update(there, needs_key=bool(now), key_checked=_proven(there["url"], now, there["kind"]), seen_at=time.time())
    short = lambda m: m.removeprefix(f"{name}/")
    if windows is not None:
        if any(n < 1024 for n in windows.values()):
            raise ValidationError("A model must hold at least 1024 tokens.")
        p["windows"] = {short(m): n for m, n in windows.items()}
    if only is not None:
        p["only"] = [short(m) for m in only]
    if memories is not None:
        p["memories"] = memories
    if key is not None:
        _keep_key(db, name, key)
    _save(db, kept)
    return _shown(db, name, p)


def remove(db: Session, name: str) -> dict:
    kept, _ = _one(db, name)
    del kept[name]
    _keep_key(db, name, "")
    if settings.answer_model.startswith(f"{name}/"):
        from src.services import app_settings
        app_settings.change(db, "answer_model", "")
    _save(db, kept)
    logger.info("provider_removed", name=name)
    return {"removed": name}


def refresh(db: Session, name: str, timeout: float = 8.0) -> dict:
    """Ask it again which models it has. One that does not answer now keeps its old list."""
    kept, p = _one(db, name)
    p.update(look(p["url"], _key(db, name), timeout), seen_at=time.time())
    _save(db, kept)
    return _shown(db, name, p)


def _refresh_old(db: Session, name: str, p: dict) -> dict:
    if time.time() - p["seen_at"] < FRESH[where(p["url"])]:
        return p
    try:
        refresh(db, name, timeout=2.0)
    except ValidationError as exc:
        logger.warning("provider_list_kept_old", name=name, reason=str(exc))
    return _all(db)[name]


def model_entries(db: Session) -> list[dict]:
    """For the list of models an app shows."""
    out = []
    for name, p in _all(db).items():
        p = _refresh_old(db, name, p)
        out += [{"id": m["id"], "object": "model", "created": 0, "owned_by": name, "where": where(p["url"])} for m in _shown(db, name, p)["models"]]
    return out


# ── answering ───────────────────────────────────────────────────────────────
_ollama_sizes: dict[tuple, int] = {}


def _ollama_size(url: str, key: str, model: str) -> int:
    if (url, model) not in _ollama_sizes:
        try:
            info = httpx.post(f"{url}/api/show", json={"model": model}, headers=headers(key), timeout=5).raise_for_status().json()["model_info"]
            _ollama_sizes[url, model] = next(v for k, v in info.items() if k.endswith(".context_length"))
        except (httpx.HTTPError, ValueError, KeyError, StopIteration) as exc:
            logger.warning("provider_window_unknown", model=model, error_type=type(exc).__name__, used=settings.unknown_window_home)
            return settings.unknown_window_home
    return min(_ollama_sizes[url, model], settings.ollama_num_ctx_max)


def find(db: Session, wanted: str) -> Answerer | None:
    """Who answers for "<name>/<model>"; None when it is not one of these, and ICE's own Ollama answers."""
    name, _, model = str(wanted or "").partition("/")
    p = _all(db).get(name) if model else None
    if p is None:
        return None
    p, key, native = _refresh_old(db, name, p), _key(db, name), p["kind"] == "ollama"
    place = where(p["url"])
    size = p["windows"].get(model) or (_ollama_size(p["url"], key, model) if native else p["models"].get(model))
    return Answerer(name=wanted, model=model, server=name, url=p["url"], native=native, where=place, memories=p["memories"], key=key,
                    window=size or (settings.unknown_window_online if place == ONLINE else settings.unknown_window_home))


def why(server: str, status: int, reason: str) -> str:
    """What went wrong, for a person. What the service itself wrote is not repeated: some put part of the key in it."""
    said = {401: "refused the key. Add it again.", 403: "does not allow this key to use the model.", 402: "says there is no credit left.",
            404: "does not have this model.", 413: "says the message is too long.", 429: "says there were too many requests, or the quota is used up."}
    if status in said:
        return f"{server} {said[status]}"
    if status >= 500:
        return f"{server} has trouble of its own at the moment ({status})."
    return f"{server} did not answer: {reason}."


def main() -> None:
    """`ice models`: the same from a terminal. The key is asked for and not shown, so it is in no command history."""
    import argparse
    from getpass import getpass

    from src.api.db import SessionLocal
    from src.services.errors import ServiceError
    parser = argparse.ArgumentParser(prog="ice models", description="Models from other servers, online or at home.")
    todo = parser.add_subparsers(dest="do", required=True)
    todo.add_parser("list")
    new = todo.add_parser("add")
    new.add_argument("server", help="an address, or one of: " + ", ".join(KNOWN))
    new.add_argument("--name", default="")
    new.add_argument("--only-this-chat", action="store_true", help="never send it what other chats hold")
    todo.add_parser("remove").add_argument("name")
    asked = parser.parse_args()
    with SessionLocal() as db:
        try:
            if asked.do == "list":
                for p in listed(db):
                    print(f"{p['name']}: {p['url']} ({p['where']}), {len(p['models'])} models, key {p['key'] or ('missing' if p['key_missing'] else 'none')}")
            elif asked.do == "remove":
                print("Removed", remove(db, asked.name)["removed"])
            else:
                got = add(db, asked.server, asked.name, getpass("Key (empty if it needs none): "), not asked.only_this_chat)
                print(f"{got['name']}: {len(got['models'])} models, for example {', '.join(m['id'] for m in got['models'][:3])}")
                if got["leaves_your_network"]:
                    print("It is online: what you write to these models, and the memories ICE adds, leave your computer.")
        except ServiceError as exc:
            parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
