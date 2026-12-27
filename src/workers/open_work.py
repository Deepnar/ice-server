"""What is left to do in a project, noticed when an exchange ends, so that the next session starts where the last one stopped (R3 2.6).

One call on the background model reads the exchange, with what is still open from before, and says what stays unfinished and what of the open things it
finished. When it names something, a second call checks each thing against the exchange. What was left becomes a task with the status `left`: noted by ICE, not planned by the person. No word or phrase decides it.

The assistant saying "done" closes nothing in a project with a repository: it is noted (`said_done_at`), and closed when it is committed, or by the person.
A project of chats has no commits; there the word closes it.
"""
import math
import uuid
from datetime import datetime, timezone

import structlog

from src.api.config import settings
from src.memory.models import Project, ProjectTask

logger = structlog.get_logger("ice.workers.open_work")

_USE_DEFAULT = object()
MOST_READ = 12_000
MOST_ASKED = 8                 # of the open things, the ones nearest in meaning to the exchange: over 50 exchanges of a real session, asked about the
                               # ones touched last 2 were closed and 50 stayed open; asked about the nearest 8 were closed and 29 stayed
MOST_COMPARED = 200
OPEN = ("left", "pending", "active")

# Over 60 exchanges of three sets (two written before any wording was tried on them): the number of things left right in 57, 1 with something too many, two
# missed; of 24 earlier things 21 judged rightly, none closed wrongly. Without the second look 56, 3 and 1. Made to write first what was asked and what
# was done, the model filled the list to please: 18 of 44 right (2026-12-27). 0.2 s when nothing is left.
PROMPT = """Below is one exchange between a person and the assistant that works on their project. The next session starts without it. Find out what is still to be done when it ends.

"left": work that was asked for, begun or agreed and is not finished at the end, so that someone has to go on with it. One entry for each piece, in one sentence that can be understood without the exchange: which function, file, page or part it is about, what has to be done, with the exact names, values and order that were given. Empty when what was asked for is finished. These are not left: what the assistant only offers or advises and the person did not ask for; something said not to exist that nobody asked for; a rule for later; a question that was answered.
"""
EARLIER = """
"earlier": for each piece of work that was open before this exchange:
- now: what this exchange says about it, in a few words, or "nothing"
- so: "finished" when it is done now; "dropped" when the person no longer wants it; "open" otherwise
A piece that is still open is not written again under "left".

Open before this exchange:
"""


# One thing too many is worse than one missed: an agent asked to go on went looking for "the file whose first line has to be checked" and never came to the
# two functions that were left. Of 13 such entries, seen while the wording was tried, this takes out 10.
SECOND_LOOK = """Below is one exchange between a person and the assistant that works on their project. Someone noted from it what is still to be done. Check each note against the exchange:
- at_the_end: what the exchange says about how far this is, in a few words
- so: "not finished" when it was asked for, begun or agreed and someone has to go on with it; "finished" when it is done; "not work" when nobody asked for it: an offer, advice, a rule for later, an answer to a question, a remark on how things are

The notes:
"""


def _embed(texts: list[str]) -> list:
    from src.memory.embedder import get_embedder
    return [[float(x) for x in vector] for vector in get_embedder().encode(texts, convert_to_tensor=False)]


def _alike(a, b) -> float:
    return sum(x * y for x, y in zip(a, b)) / (math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b)) or 1.0)


def _schema(names) -> dict:
    text = {"type": "string"}
    fields = {"left": {"type": "array", "maxItems": 6, "items": text}}
    if names:
        one = {"type": "object", "additionalProperties": False, "required": ["id", "now", "so"],
               "properties": {"id": {"type": "string", "enum": names}, "now": text, "so": {"type": "string", "enum": ["finished", "dropped", "open"]}}}
        fields = {"earlier": {"type": "array", "minItems": len(names), "maxItems": len(names), "items": one}, **fields}
    return {"type": "object", "additionalProperties": False, "required": list(fields), "properties": fields}


def ask(llm, said: str, earlier: list[str]):
    """(what is left, what became of each of *earlier*), or None when the model gave no answer that can be used."""
    names = [f"W{n}" for n in range(1, len(earlier) + 1)]
    before = EARLIER + "\n".join(f"{name}: {what}" for name, what in zip(names, earlier)) + "\n" if earlier else ""
    answer = llm(f"{PROMPT}{before}\nThe exchange:\n{said[:MOST_READ]}", 500 + 60 * len(names), schema=_schema(names))
    if not isinstance(answer, dict) or not isinstance(answer.get("left"), list):
        return None
    so = {a.get("id"): a.get("so") for a in answer.get("earlier") or [] if isinstance(a, dict)}
    left = [words.strip()[:500] for words in answer["left"] if isinstance(words, str) and words.strip()]
    return _checked(llm, said, left) if left else left, [so.get(name, "open") for name in names]


def _checked(llm, said: str, left: list[str]) -> list[str]:
    from src.workers.decision_extractor import _answers_schema
    names = [f"N{n}" for n in range(1, len(left) + 1)]
    listed = "\n".join(f"{name}: {words}" for name, words in zip(names, left))
    answer = llm(f"{SECOND_LOOK}{listed}\n\nThe exchange:\n{said[:MOST_READ]}", 100 + 90 * len(names), schema=_answers_schema(names, ("at_the_end",), ["not finished", "finished", "not work"]))
    if not isinstance(answer, dict) or not isinstance(answer.get("answers"), list):
        logger.warning("open_work_not_checked", left=len(left), fallback="all of it is noted")
        return left
    so = {a.get("id"): a.get("so") for a in answer["answers"] if isinstance(a, dict)}
    return [words for name, words in zip(names, left) if so.get(name, "not finished") == "not finished"]


def note_open_work(db, project_id=None, text_content: str = "", source_batch=None, origin: str = "", when=None, llm=_USE_DEFAULT) -> dict:
    """The job callable, for an exchange or (*origin* "commit:…") a commit's message: a commit only finishes, and what it finishes is done."""
    project = db.get(Project, uuid.UUID(str(project_id))) if project_id else None
    if project is None or not (text_content or "").strip():
        return {"status": "noop"}
    when = (datetime.fromisoformat(when) if isinstance(when, str) else when) or datetime.now(timezone.utc)
    committed = origin.startswith("commit:")
    open_all = (db.query(ProjectTask).filter(ProjectTask.project_id == project.id, ProjectTask.status.in_(OPEN), ProjectTask.created_at < when)
                .order_by(ProjectTask.updated_at.desc()).limit(MOST_COMPARED).all())
    if committed and not open_all:
        return {"status": "noop"}
    meant = dict(zip((task.id for task in open_all), _embed([task.title for task in open_all]))) if open_all else {}
    open_now = open_all
    if len(open_all) > MOST_ASKED:
        here = _embed([text_content[:6000]])[0]
        open_now = sorted(open_all, key=lambda task: -_alike(here, meant[task.id]))[:MOST_ASKED]
    if llm is _USE_DEFAULT:
        from src.workers.maintenance_agent import make_llm_decider
        llm = make_llm_decider(system=None)
    answer = ask(llm, text_content, [task.title for task in open_now]) if llm else None
    if answer is None:
        logger.warning("open_work_not_read", project_id=str(project.id), origin=origin, fallback="nothing noted, nothing closed")
        return {"status": "not_read"}
    left, became = answer
    closed = []
    for task, so in zip(open_now, became):
        if so == "dropped" and task.status == "left":          # what the person planned is dropped by the person
            task.status = "dropped"
        elif so == "finished":
            task.said_done_at = when
            if committed or not project.roots:
                task.status = "done"
        else:
            continue
        task.updated_at = when
        closed.append({"task": str(task.id), "so": so, "status": task.status})
    noted = []
    left = [] if committed else left
    for words, here in zip(left, _embed(left) if left else []):
        same = next((task for task in open_all if task.status == "left" and _alike(here, meant[task.id]) >= settings.open_work_same_threshold), None)
        if same is not None:                                   # "13 warnings", then "9 warnings": the later words say how it stands
            same.title, same.updated_at, same.said_done_at, same.status = words, when, None, "left"
            continue
        task = ProjectTask(project_id=project.id, title=words, status="left", source_batch=uuid.UUID(str(source_batch)) if source_batch else None, created_at=when, updated_at=when)
        db.add(task)
        noted.append(task)
    db.commit()
    if noted or closed:
        logger.info("open_work_noted", project_id=str(project.id), origin=origin, left=len(noted), earlier=closed)
    return {"status": "read", "left": [str(task.id) for task in noted], "earlier": closed}


def close_committed(db, project_id, committed_at: datetime) -> int:
    """What was said to be finished is finished once it is committed. Returns how many."""
    rows = db.query(ProjectTask).filter(ProjectTask.project_id == project_id, ProjectTask.status.in_(OPEN), ProjectTask.said_done_at.isnot(None),
                                        ProjectTask.said_done_at <= committed_at).all()
    for task in rows:
        task.status = "done"
    return len(rows)
