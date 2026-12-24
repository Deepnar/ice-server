"""The answering model may look in memory once more, when what the person asks for is not in what it was given.

ICE searches before it knows what the answer needs; the model is the first to see that something is missing. It says so with one line, in its own words for what
to look for. ICE holds back the first words of an answer until it is clear that they are not that line, searches wider with those words, and asks the model again.
The person sees "looking again" and then one answer. When it is still not there, the model says so and names the closest memories, with their dates.
"""
import json
from contextlib import aclosing

from src.api.prompt_assembler import SAY_WHEN_ABSENT

MARK = "LOOK_IN_MEMORY:"
LONGEST = 400                                    # characters of what to look for
SEARCHES = 3                                     # further searches in one look

OFFER = f"""

You were shown only a part of the person's memory, and ICE can search all of it once more. When the person asks about something of their own that the conversation and the \
context above do not contain (what was said, written, planned, decided or made before, also when they speak of it as if you knew it), do not guess, do not answer from \
published works or general knowledge, do not ask what they mean, and do not say yet that it is not there. Reply with only this one line, which starts the search:
{MARK} first search | second search | third search
The searches are your own: the same thing in other words, a name or the wider subject, a sentence as it may have been said. Answer as usual when the context holds it, and \
for general knowledge, new tasks and small talk."""

LOOKED = """

You looked in memory again{words}. What was found is above. If what the person asks for is still not in it, do not guess: say in one sentence that you cannot find it. \
Only if something above is really about the same thing, name it with its date (three at most) and ask if that is meant; if nothing is, name nothing and ask for a hint, such \
as when it was or what else was talked about."""


def looked(searches: list) -> str:
    return LOOKED.format(words=", for: " + "; ".join(searches) if searches else "")


def offered(messages: list) -> list:
    """The prompt of the first try. "Say that it is not there" is left out until ICE has looked twice: with both, the model said so and did not look."""
    return with_note([{**m, "content": m["content"].replace(SAY_WHEN_ABSENT, "")} if m["role"] == "system" else m for m in messages], OFFER)


def with_note(messages: list, note: str) -> list:
    """The same prompt with one more thing said to the model."""
    first, *rest = messages
    return [{**first, "content": first["content"] + note}, *rest] if first["role"] == "system" else [{"role": "system", "content": note.strip()}, *messages]


def _said(raw: str) -> str:
    out = []
    for line in raw.split("\n"):
        if line.startswith("data:") and line.strip() != "data: [DONE]":
            try:
                out += [(c.get("delta") or {}).get("content") or "" for c in json.loads(line[5:]).get("choices") or []]
            except ValueError:                   # half a line: the rest comes with the next chunk
                continue
    return "".join(out)


async def answer_or_wish(chunks, wish: list, question: str):
    """The answer's chunks as they come; or nothing, and `wish` gets what the model wants to look for."""
    held, decided = "", False
    async with aclosing(chunks) as source:
        async for chunk in source:
            if decided:
                yield chunk
                continue
            held += chunk
            start = _said(held).lstrip(" \n*`")
            if start.startswith(MARK):
                words = start[len(MARK):].lstrip(" *`")
                if "\n" in words or len(words) >= LONGEST:
                    break
            elif start and not MARK.startswith(start):
                decided = True
                yield held
            elif not start and held.endswith("\n"):     # only thinking so far: shown as it comes
                yield held
                held = ""
    start = _said(held).lstrip(" \n*`")
    if not decided and start.startswith(MARK):
        first_line = start[len(MARK):].strip(" *`\n").split("\n")[0][:LONGEST]
        wish += [w for w in (w.strip(" *`<>\"") for w in first_line.split("|")) if w][:SEARCHES]
        wish += [] if wish else [question]
        return
    if not decided and held:
        yield held
