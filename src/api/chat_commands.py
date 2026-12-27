"""The commands a person can type, `/remember ...`, and the one list of them that every app shows (C11).

The list has the shape agents and editors already use for theirs (a name, a description, a hint for what follows: ACP, T3 Code, Pi), so an app's menu,
the terminal and typed text all come from COMMANDS here. A command never reaches the model and is not stored as an exchange.

What cannot be taken back, or is a guess, is asked first: the reply carries one question, and `/yes` or `/no` answers it. An app shows the same question
as buttons (`ask`). Any command can ask this way.

A message is a command only when it begins with / and a word: a path, a web address or pasted code is a message like any other. A word that is no command
is not sent to the model either; the nearest ones are named.
"""
import difflib
import json
import re
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

import structlog

from src.api.config import settings
from src.memory.branches import said_in
from src.memory.models import EpisodicMemory, ReviewQueue
from src.memory.source import source_units
from src.services import bookmarks as bookmarks_svc
from src.services import chat_memory
from src.services import conversations as conversations_svc
from src.services import facts as facts_svc
from src.services import projects as projects_svc
from src.services import retrieval_svc
from src.services import review as review_svc
from src.services import slots as slots_svc
from src.services.errors import ConflictError, NotFoundError, ValidationError

logger = structlog.get_logger("ice.api.chat_commands")

# chat: (until when, what a yes does, what a no does). In memory only: after a restart nothing waits, and nothing happened.
_WAITING: dict = {}


@dataclass(frozen=True)
class Command:
    name: str
    about: str
    run: Callable                      # (db, conv, args, body, scope) -> text, or a dict with text and more
    hint: str = ""
    group: str = "memory"
    choices: Optional[Callable] = None  # (db, conv) -> [(value, label)], for completing what is typed
    in_project: bool = False
    opens: str = ""                    # the screen an app has for this
    old: tuple = ()                    # names it had before


def command_sse_stream(text: str, model: str = "ice-commands"):
    """Render a confirmation as a minimal OpenAI chat.completion.chunk SSE
    stream — one content chunk, a finish chunk, [DONE]. Any OpenAI-compatible
    frontend displays it like a normal assistant reply."""
    cid = f"chatcmpl-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    def _chunk(delta: dict, finish: Optional[str]) -> str:
        return "data: " + json.dumps({
            "id": cid, "object": "chat.completion.chunk", "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        }) + "\n\n"

    yield _chunk({"role": "assistant", "content": text}, None)
    yield _chunk({}, "stop")
    yield "data: [DONE]\n\n"


def _match(typed: str) -> Optional[tuple[str, str, str]]:
    """The command word, the rest of its line, and the lines below; None when it is an ordinary message."""
    first, _, below = (typed or "").strip().partition("\n")
    found = re.fullmatch(r"/([^\W\d_][\w-]*)(?:\s+(.*))?", first.strip())
    if found is None:
        return None
    word, args = found[1].lower(), (found[2] or "").strip()
    if word == "ice" and args:                    # "/ice tasks", for an app where the short name is taken
        word, _, args = args.partition(" ")
        word, args = word.lower(), args.strip()
    return word.removeprefix("ice-"), args, below.strip()


def is_command(typed: str) -> bool:
    return _match(typed) is not None


def listed(db, conv=None) -> list[dict]:
    """For an app's menu. `input` is absent when nothing follows the name."""
    out = []
    for c in COMMANDS:
        there = not c.in_project or bool(conv is not None and conv.project_id)
        out.append({"name": c.name, "description": c.about, **({"input": {"hint": c.hint}} if c.hint else {}), "group": c.group,
                    "completes": c.choices is not None, "opens": c.opens or None, "available": there, "why_not": None if there else NO_PROJECT})
    return out


def choices(db, name: str, conv=None, typed: str = "") -> list[dict]:
    """What may follow a command, for completing it while it is typed."""
    command = BY_NAME.get(name.lower())
    if command is None:
        raise NotFoundError(f"There is no command /{name}.")
    if command.choices is None or (command.in_project and (conv is None or not conv.project_id)):
        return []
    typed = typed.lower()
    return [{"value": v, "label": label} for v, label in command.choices(db, conv) if typed in f"{v} {label}".lower()][:50]


def try_handle(db, runtime, conv, text: str, scope: Optional[dict] = None) -> Optional[dict]:
    """Do what a typed command says. None when *text* is an ordinary message; else a dict with `command`, `text` (the reply), `outcome`
    (done, shown, asked, refused, failed, unknown, send), `ask` (a question for the person) and `opens` (a screen)."""
    parts = _match(text)
    if parts is None:
        return None
    word, args, below = parts
    chat = str(conv.id)                           # the chat itself may be gone afterwards
    command, reply = BY_NAME.get(word), {"ask": None, "opens": None}
    if command is None:
        near = difflib.get_close_matches(word, BY_NAME, n=3, cutoff=0.6)
        reply.update(outcome="unknown", text=f"Unknown command `/{word}`. Nothing was sent to the model. "
                     + (f"Did you mean {' or '.join(f'`/{BY_NAME[n].name}`' for n in dict.fromkeys(near))}? " if near else "") + "`/help` lists them all.")
    else:
        word = command.name
        try:
            if command.in_project and not conv.project_id:
                raise ValidationError(NO_PROJECT)
            got = command.run(db, conv, args, below, scope)
            reply.update({"outcome": "shown", "opens": command.opens or None, **(got if isinstance(got, dict) else {"text": got})})
        except (ValidationError, NotFoundError, ConflictError) as e:
            db.rollback()
            reply.update(outcome="refused", text=f"⚠ /{word}: {e}")
        except Exception as e:  # noqa: BLE001 — a failed command must still never become a prompt
            db.rollback()
            logger.exception("chat_command_failed", command=word)
            reply.update(outcome="failed", text=f"⚠ /{word} did not work ({type(e).__name__}). The log says more: `ice logs`.")
    logger.info("chat_command", command=word, conversation_id=chat, outcome=reply["outcome"])
    return {"handled": True, "command": word, **reply}


def _deeper(db, conv, args, body, scope):
    """Not answered here: the question goes to the model, with the wide search. An app that runs commands itself sends `send` as a message with `deeper: true`."""
    question = "\n".join(p for p in (args, body) if p)
    if not question:
        last = db.query(EpisodicMemory).filter(said_in(db, conv.id)).order_by(EpisodicMemory.timestamp.desc()).first()
        question = "\n".join(u.text for u in source_units(last) if u.role == "user") if last is not None else ""
    if not question.strip():
        raise ValidationError("nothing was asked in this chat yet; write the question after /deeper")
    return {"text": "Looking further in memory.", "outcome": "send", "send": question}


def _done(text: str) -> dict:
    return {"text": text, "outcome": "done"}


def _asked(conv, text: str, question: str, yes: Callable, no: Optional[Callable] = None, options: Optional[list[str]] = None) -> dict:
    """Ask before doing. *yes* is called with the db and the numbers chosen (all of them when there is nothing to choose)."""
    minutes = settings.chat_confirm_ttl_seconds // 60
    _WAITING[str(conv.id)] = (time.monotonic() + settings.chat_confirm_ttl_seconds, yes, no, len(options or []))
    how = "`/yes 1 3` for some, `/yes all` for all of them, `/no` for none" if options and len(options) > 1 else "`/yes` or `/no`"
    return {"text": f"{text}\n\n**{question}** {how} (within {minutes} minutes).", "outcome": "asked",
            "ask": {"question": question, "options": [{"value": str(n), "label": o} for n, o in enumerate(options or [], 1)], "yes": "/yes", "no": "/no",
                    "seconds": settings.chat_confirm_ttl_seconds}}


def _waiting(conv):
    until, *rest = _WAITING.get(str(conv.id), (0, None, None, 0))
    if time.monotonic() > until:
        _WAITING.pop(str(conv.id), None)
        raise ValidationError("Nothing here waits for an answer.")
    return rest


def _yes(db, conv, args, below, scope):
    chat, (yes, _, many) = str(conv.id), _waiting(conv)
    chosen = list(range(1, many + 1))
    if many > 1:
        if not args:
            raise ValidationError(f"Which ones? For example `/yes 1`, or `/yes all` for all {many}.")
        if args.lower() != "all":
            words = re.split(r"[\s,]+", args.strip(" ,"))
            if not all(w.isdigit() and 1 <= int(w) <= many for w in words):
                raise ValidationError(f"Give numbers from 1 to {many}, or `all`.")
            chosen = sorted({int(w) for w in words})
    got = yes(db, chosen)
    _WAITING.pop(chat, None)
    return _done(got) if isinstance(got, str) else got


def _no(db, conv, args, below, scope):
    _, no, _ = _waiting(conv)
    if no is not None:
        no(db)
    _WAITING.pop(str(conv.id), None)
    return _done("Nothing was changed.")


# ── memory ──────────────────────────────────────────────────────────────────
def _place(conv, args: str):
    """Which notes an `@project` or `@chat` at the end of the line means."""
    words = args.split()
    last = words[-1].lower() if words else ""
    if last == "@project":
        if not conv.project_id:
            raise ValidationError(NO_PROJECT)
        return "project", {"project_id": str(conv.project_id)}, args.rsplit(None, 1)[0] if len(words) > 1 else ""
    if last in ("@chat", "@conversation"):
        return "conversation", {"conversation_id": str(conv.id)}, args.rsplit(None, 1)[0] if len(words) > 1 else ""
    return "global", {}, args


def _to_notes(db, conv, args: str, below: str, usual: dict):
    """Into the notes that are in every prompt. `in <name>` before the place says which; *usual* is the one meant otherwise."""
    tier, anchor, rest = _place(conv, args)
    slot, named = usual[tier], re.search(r"(?:^|\s)in\s+(\w+)$", rest)
    if named and named[1] in slots_svc.VALID_SLOTS[tier]:
        slot, rest = named[1], rest[:named.start()]
    content = "\n".join(x for x in (rest.strip(), below) if x)
    if not content:
        raise ValidationError("Write what to keep after it.")
    got = slots_svc.append_to_slot(db, slot, content, updated_by="chat_command", scope_tier=tier, **anchor)
    where = {"global": "every chat", "project": "every chat of this project", "conversation": "this chat"}[tier]
    return _done(f"Kept in **{tier} · {slot}**, given with every message in {where} ({got['token_count']} tokens)."
                 + (f"\n⚠ {got['warning']}." if got.get("truncated") else ""))


def _always(db, conv, args, below, scope):
    return _to_notes(db, conv, args, below, {"global": "user_preferences", "project": "conventions", "conversation": "conversation_focus"})


def _remember(db, conv, args, below, scope):
    tier, _, rest = _place(conv, args)
    named = re.search(r"\s+in\s+(\w+)$", rest)
    if tier != "global" or (named and named[1] in slots_svc.VALID_SLOTS["global"]):
        return _to_notes(db, conv, args, below, dict.fromkeys(slots_svc.VALID_SLOTS, "pending_items"))
    text = "\n".join(x for x in (args, below) if x)
    if not text:
        raise ValidationError("Write what to remember after it.")
    apart = conv.memory_scope_type in ("none", "chat", "manual")
    bookmarks_svc.remember_note(db, text, embedder=conversations_svc._forget_embedder(), project_id=None if apart else conv.project_id)
    if apart:
        return _done("Remembered for your other chats. This chat does not use what is said outside it (`/uses`); `/always … @chat` gives it something of its own.")
    return _done(f"Remembered{' in this project' if conv.project_id else ''}. ICE brings it up when it fits.")


def _notes(db, conv, args, below, scope):
    tier = {"chat": "conversation"}.get(args.lower(), args.lower()) or None
    if tier is not None and tier not in slots_svc.VALID_SLOTS:
        raise ValidationError("say global, project or chat, or nothing for all of them")
    rows = []
    for t, anchor in (("global", {}), ("project", {"project_id": str(conv.project_id)} if conv.project_id else None), ("conversation", {"conversation_id": str(conv.id)})):
        if anchor is None or (tier and t != tier):
            continue
        rows += [f"- **[{t} · {s['slot_name']}]** {_short(s['content'], 160)}" for s in slots_svc.list_slots(db, scope_tier=t, **anchor) if s["content"]]
    return "**What ICE is given with every message**\n" + "\n".join(rows) if rows else "No notes yet. `/always` adds one."


def _short(text, size: int) -> str:
    text = " ".join((text or "").split())
    return text if len(text) <= size else text[:size].rstrip() + "…"


def _knows(db, conv, args, below, scope):
    if not args:
        raise ValidationError("Write a word or a name after it.")
    got = facts_svc.list_facts(db, search=args, limit=12)
    if not got["facts"]:
        return f"No fact holds “{args}”. `/search` looks through whole exchanges as well."
    lines = [f"- {f['text']} ({f['said_at'][:10]}{', said ' + str(f['times_said']) + ' times' if f['times_said'] > 1 else ''})" for f in got["facts"]]
    return f"**{got['total']} fact{'s' if got['total'] != 1 else ''} with “{args}”**\n" + "\n".join(lines) + (f"\n…and {got['total'] - 12} more." if got["total"] > 12 else "")


def _search(db, conv, args, below, scope):
    query = " ".join(x for x in (args, below) if x)
    if not query:
        raise ValidationError("Write what to look for after it.")
    got = retrieval_svc.context_for(db, query, scope={"conversation_id": str(conv.id), **(scope or {})})["fragments"]
    if not got:
        return f"Nothing in memory about “{query}”."
    return (f"**{len(got)} memor{'y' if len(got) == 1 else 'ies'} about “{query}”**\n" + "\n".join(f"{n}. `[{f['source_type']}]` {_short(f['text'], 240)}" for n, f in enumerate(got[:12], 1))
            + (f"\n…and {len(got) - 12} more." if len(got) > 12 else ""))


def _forget(db, conv, args, below, scope):
    query = "\n".join(x for x in (args, below) if x)
    if not query:
        raise ValidationError("Write what to forget after it.")
    got = conversations_svc.propose_forget(db, str(conv.id), query, proposed_by="chat_command")
    if not got["queued"]:
        return f"Nothing in memory about “{query}”."
    item, found = got["item_id"], [("turns", t) for t in got["turns"]] + [("facts", f) for f in got.get("facts", [])]
    options = [f"exchange of {m['date'] or 'unknown date'}: “{_short(m['excerpt'], 110)}”" if kind == "turns" else f"fact: {_short(m['description'], 110)}" for kind, m in found]

    def yes(db, chosen):
        row = db.get(ReviewQueue, uuid.UUID(item))
        kept = [found[n - 1] for n in chosen]
        row.item_content = {**row.item_content, "turns": [m for kind, m in kept if kind == "turns"], "facts": [m for kind, m in kept if kind == "facts"]}
        db.commit()
        review_svc.approve(db, item)
        return f"Forgotten: {len(kept)} of {len(found)}. This cannot be undone."
    lines = "\n".join(f"{n}. {o}" for n, o in enumerate(options, 1))
    return _asked(conv, f"**The nearest to “{_short(query, 80)}”.** The list may hold others that are only alike.\n{lines}", "Which should be deleted for good?",
                  yes, lambda db: review_svc.reject(db, item), options)


def _bookmark(db, conv, args, below, scope):
    try:
        latest = bookmarks_svc.latest_turn(db, str(conv.id))
    except NotFoundError:
        raise ValidationError("Nothing to keep yet. An exchange is stored a moment after its answer ends.") from None
    got = bookmarks_svc.bookmark_turn(db, latest["turn_id"])
    return _done(f"Bookmarked, and always kept word for word: “{_short(got['raw_text'], 120)}”")


# ── this chat ───────────────────────────────────────────────────────────────
USES = {"everything": "all your chats", "project": "the chats of its project", "chosen": "the chats you picked", "this-chat": "only what is said here",
        "private": "only what is said here, and nothing is learned from it"}
_OLD_USES = {"auto": "everything", "all": "everything", "chat": "this-chat", "none": "private", "manual": "chosen", "this_chat": "this-chat"}


def _uses(db, conv, args, below, scope):
    word = _OLD_USES.get(args.lower(), args.lower())
    if word and word not in USES:
        raise ValidationError("say one of: " + ", ".join(USES))
    got = chat_memory.choose(db, str(conv.id), use=word.replace("-", "_")) if word else chat_memory.get(db, str(conv.id))
    now = got["uses"].replace("_", "-")
    said = f"This chat uses **{now}**: {USES[now]} ({got['other_chats_now']} other chats now)." + ("" if got["used_elsewhere"] or now == "private" else " Other chats may not use it.")
    return _done(said) if word else said


def _keep_here(db, conv, args, below, scope):
    if args.lower() not in ("", "on", "off"):
        raise ValidationError("say nothing after it, or off")
    chat_memory.choose(db, str(conv.id), used_elsewhere=args.lower() == "off")
    return _done("Other chats may use this one again." if args.lower() == "off" else "No other chat will use what is said here. This chat still uses the others.")


def _render_manifest(m: dict) -> str:
    d, c = m["deleted"], m["codex"]
    parts = [(d["episodic_turns"] + d["cold_storage_rows"], "exchange", "exchanges"), (c["facts_expired"], "fact known only from here", "facts known only from here"),
             (d["batch_summaries"] + d["conversation_summaries"] + d["session_summaries"], "summary", "summaries"), (d["conversation_slots"], "note of this chat", "notes of this chat"),
             (m["decisions_expired"], "decision made here", "decisions made here"), (m["procedural_pruned"], "habit seen here", "habits seen here")]
    lines = [f"- {n} {one if n == 1 else many}" for n, one, many in parts if n]
    kept = c["facts_support_pruned"]
    return ("**Nothing is deleted yet.** This would go:\n" if m["dry_run"] else "**Chat deleted.** Gone:\n") + "\n".join(lines or ["- the chat itself; nothing was remembered from it"]) + (
        f"\n\n{kept} fact{'s' if kept != 1 else ''} also said in other chats stay{'s' if kept == 1 else ''}." if kept else "") + (
        f"\n\n{m['versions']} versions of this chat go together." if m.get("versions", 1) > 1 else "") + (
        f"\n\n{begun} chat{'s' if begun != 1 else ''} begun from it lose{'s' if begun == 1 else ''} what came from here." if (begun := m.get("chats_begun_from_it")) else "") + f"\n\n⚠ {m['logs_caveat']}"


def _delete_chat(db, conv, args, below, scope):
    chat = str(conv.id)
    return _asked(conv, _render_manifest(conversations_svc.delete_conversation(db, chat, dry_run=True)), "Delete this chat for good?",
                  lambda db, _: _render_manifest(conversations_svc.delete_conversation(db, chat, dry_run=False)))


# ── the project of this chat ────────────────────────────────────────────────
NO_PROJECT = "This chat is in no project. `/project <name>` puts it in one."


def _project(db, conv, args, below, scope):
    chat = str(conv.id)
    if not args:
        if not conv.project_id:
            return NO_PROJECT
        p = projects_svc.project_status(db, conv.project_id)
        return f"**{p['name']}**" + (f": {p['goal']}" if p["goal"] else "") + f"\n{len(p['chats'])} chats · {p['tasks_open']} open tasks · {p['decisions_active']} decisions" + (f" · {p['roots'][0]}" if p["roots"] else "")
    if args.lower() == "none":
        chat_memory.choose(db, chat, project="")
        return _done("This chat is in no project now.")

    def put(db, _=None):
        return f"This chat is in **{chat_memory.choose(db, chat, project=args)['project']['name']}** now, and uses that project's chats."
    try:
        return _done(put(db))
    except NotFoundError:
        def make(db, _):
            projects_svc.register_project(db, args)
            return put(db)
        return _asked(conv, f"There is no project called “{args}”.", f"Make a project “{args}” and put this chat in it?", make)


def _goal(db, conv, args, below, scope):
    if not args:
        return projects_svc.project_status(db, conv.project_id)["goal"] or "No goal yet. Write it after `/goal`."
    projects_svc.set_goal(db, conv.project_id, "\n".join(x for x in (args, below) if x))
    return _done("The goal of this project is set.")


def _open_tasks(db, conv) -> list[dict]:
    """Oldest first, so that a number means the same task until one is finished."""
    return sorted((t for t in projects_svc.task_list(db, conv.project_id) if t["status"] in ("pending", "active", "left")), key=lambda t: t["created_at"])


def _tasks(db, conv, args, below, scope):
    tasks, change = _open_tasks(db, conv), re.fullmatch(r"(done|drop|start)\s+(\d+)", args.lower())
    if change:
        if not 1 <= int(change[2]) <= len(tasks):
            raise ValidationError(f"there {'is' if len(tasks) == 1 else 'are'} {len(tasks)} open task{'' if len(tasks) == 1 else 's'}")
        task = tasks[int(change[2]) - 1]
        status, said = {"done": ("done", "Done"), "drop": ("dropped", "Dropped"), "start": ("active", "Started")}[change[1]]
        projects_svc.task_set_status(db, task["task_id"], status, conv.project_id)
        return _done(f"{said}: {task['title']}")
    if args:
        projects_svc.task_add(db, conv.project_id, args)
        return _done(f"Task added: {args}")
    return "**Open tasks**\n" + "\n".join(f"{n}. {t['title']}{ {'active': ' (started)', 'left': ' (left open)'}.get(t['status'], '')}" for n, t in enumerate(tasks, 1)) if tasks else "No open tasks."


def _traps(db, conv, args, below, scope):
    if args:
        got = projects_svc.decision_add(db, conv.project_id, args, below, "incident")
        return _done("That was already recorded." if got["status"] == "duplicate" else "Added to the traps.")
    rows = projects_svc.decisions_list(db, conv.project_id, "incident")
    text = "**Traps: what went wrong here before**\n" + "\n".join(f"- {d['decision']}{' — ' + _short(d['rationale'], 200) if d['rationale'] else ''}" for d in rows) if rows else "No traps yet."
    offers = [str(row.id) for row in projects_svc.trap_offers(db, conv.project_id)][:9]
    if not offers:
        return text
    about = [db.get(ReviewQueue, uuid.UUID(i)).item_content for i in offers]

    def yes(db, chosen):
        for n, item in enumerate(offers, 1):
            (review_svc.approve if n in chosen else review_svc.reject)(db, item)
        return f"Added {len(chosen)} to the traps."

    def no(db):
        for item in offers:
            review_svc.reject(db, item)
    options = [f"{_short(c['rule'], 160)} — {_short(c['happened'], 120)}" for c in about]
    return _asked(conv, text + "\n\nICE noticed that these came out of something that went wrong. They hold either way:\n" + "\n".join(f"{n}. {o}" for n, o in enumerate(options, 1)),
                  "Add to the traps?", yes, no, options)


def _decide(kind: str):
    def run(db, conv, args, below, scope):
        if not args:
            rows = [d for d in projects_svc.decisions_list(db, conv.project_id) if (d["type"] == "constraint") == (kind == "constraint")]
            title = "Rules for this project" if kind == "constraint" else "Decisions"
            return f"**{title}**\n" + "\n".join(f"- {d['decision']}{' — ' + _short(d['rationale'], 160) if d['rationale'] else ''} ({(d['since'] or '')[:10]})" for d in rows) if rows else "None yet."
        got = projects_svc.decision_add(db, conv.project_id, args, below, kind)
        if got["status"] == "superseded":         # judged by how alike they sound, so the person is told which, and can say no
            project, old = conv.project_id, got["superseded"]
            before = next((d["decision"] for d in projects_svc.decisions_list(db, project, include_superseded=True, limit=500) if d["id"] == old), "an earlier one")
            return _asked(conv, f"Recorded. It takes the place of “{_short(before, 160)}”.", "Do both still hold?",
                          lambda db, _: f"Both hold: “{_short(projects_svc.decision_keep(db, project, old)['decision'], 160)}” is back.")
        return _done("That was already recorded." if got["status"] == "duplicate" else "Recorded.")
    return run


# ── ICE itself ──────────────────────────────────────────────────────────────
def _import(db, conv, args, below, scope):
    from src.services import ingestion
    got = ingestion.import_status(db)
    if got["status"] == "none":
        return "No chats were imported yet. Send the file you got from ChatGPT, Claude, Gemini or DeepSeek on the import page."
    return f"The last import: **{got['status']}**, {got['done_conversations'] or 0} of {got['total_conversations'] or 0} chats." + (f" {got['error']}" if got["error"] else "")


def _background(db, conv, args, below, scope):
    from src.api.core import get_core
    core = get_core()
    runtime = core.runtime if core is not None else None
    if runtime is None:
        raise ValidationError("Background work is off.")
    if args.lower() == "now":
        count = runtime.run_now()
        return _done(f"Doing it now: {count} waiting." if count else "Nothing waits.")
    if args:
        raise ValidationError("say nothing after it, or now")
    s = runtime.status()
    lines = [f"- now: {r['about']}" for r in s["running"]] + [f"- waiting: {w['about']} ({w['count']})" for w in s["waiting"]]
    return f"**Background work: {s['state'].replace('_', ' ')}**" + (f" (hours: {s['hours']})" if s["hours"] else "") + "".join(f"\n{line}" for line in lines)


def _doctor(db, conv, args, below, scope):
    from src.services.doctor import check
    return "\n".join(f"- {'ok' if r['ok'] else '**missing**'} · {r['name']}: {r['found']}" + ("" if r["ok"] else f" → {r['do']}") for r in check()["checks"])


def _help(db, conv, args, below, scope):
    out = []
    for group, title in GROUPS.items():
        rows = [f"- `/{c.name}{' ' + c.hint if c.hint else ''}` — {c.about}" for c in COMMANDS if c.group == group]
        out.append(f"**{title}**\n" + "\n".join(rows))
    return "\n\n".join(out)


GROUPS = {"memory": "Memory", "chat": "This chat", "project": "This chat's project", "ice": "ICE"}
COMMANDS = (
    Command("remember", "Tell ICE something; it comes up when it fits", _remember, "what to remember"),
    Command("always", "Give ICE something with every message", _always, "what to always know [@project | @chat]"),
    Command("notes", "What ICE is given with every message", _notes, "[global | project | chat]", choices=lambda db, conv: [("global", "every chat"), ("project", "this project"), ("chat", "this chat")],
            opens="notes", old=("slots",)),
    Command("knows", "The facts ICE has about something", _knows, "a word or a name", opens="facts"),
    Command("search", "Look through memory without asking the model", _search, "what to look for"),
    Command("deeper", "Look further in memory and answer again", _deeper, "[a question; without one, the last]"),
    Command("forget", "Find memories and choose which to delete", _forget, "what to forget"),
    Command("bookmark", "Keep the last exchange word for word", _bookmark),
    Command("uses", "What this chat may remember", _uses, "[" + " | ".join(USES) + "]", "chat", lambda db, conv: list(USES.items()), opens="chat-memory", old=("scope",)),
    Command("keep-here", "No other chat may use this one", _keep_here, "[off]", "chat"),
    Command("delete-chat", "Delete this chat and what came from it", _delete_chat, group="chat", old=("delete-conversation",)),
    Command("yes", "Answer the question ICE just asked", _yes, "[numbers | all]", "chat"),
    Command("no", "Answer it with no", _no, group="chat"),
    Command("project", "The project of this chat, or put it in one", _project, "[name | none]", "project",
            lambda db, conv: [(p["name"], p["goal"] or "") for p in projects_svc.list_projects(db)] + [("none", "in no project")], opens="project"),
    Command("goal", "What this project is for", _goal, "[the goal]", "project", in_project=True),
    Command("tasks", "Open tasks, or add one", _tasks, "[new task | done 1 | start 1 | drop 1]", "project",
            lambda db, conv: [(f"done {n}", t["title"]) for n, t in enumerate(_open_tasks(db, conv), 1)], in_project=True, opens="project"),
    Command("decisions", "What was decided, or add one with its reason on the next line", _decide("decision"), "[a decision]", "project", in_project=True, opens="project"),
    Command("rules", "What everyone working on this project must respect", _decide("constraint"), "[a rule]", "project", in_project=True),
    Command("traps", "What went wrong here before, or add one with what happened on the next line", _traps, "[what to look out for]", "project", in_project=True, opens="project"),
    Command("import-chats", "Chats from other assistants: how far the import is", _import, group="ice", opens="import"),
    Command("background", "What ICE is doing by itself", _background, "[now]", "ice", lambda db, conv: [("now", "do what waits now")], opens="background"),
    Command("doctor", "What works and what is missing", _doctor, group="ice"),
    Command("help", "This list", _help, group="ice"),
)
BY_NAME = {name: c for c in COMMANDS for name in (c.name, *c.old)}
