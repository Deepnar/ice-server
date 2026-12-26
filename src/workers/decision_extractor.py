"""What was settled in a project, taken from what is said in it and from its commit messages (E8).

One call on the background model reads an exchange and says first what kind it was: nothing settled, one change, or something that holds from now on. Only
the last gives rules. No word or phrase decides whether an exchange is read: a list of them ("we decided", "going with") found none of nine rules in twenty
exchanges of a coding project, this finds them (R3 2.3).

A new rule is compared with the ones in force that are nearest in meaning, in one more call: the same thing again is not kept twice; one that cannot hold
beside it is replaced, journaled, and `review.undo` brings it back. When that call fails both stand, and the log says so. What was said earlier never
replaces what was said later, in whatever order they are read.

Runs after each exchange of a chat in a project (post_flight) and, for commit messages, as the runtime job `decision_extract` (reconciler).
"""
import uuid
from datetime import datetime, timezone
from typing import Optional

import structlog
from sqlalchemy import text

from src.memory.models import Decision, ReviewQueue

logger = structlog.get_logger("ice.workers.decision_extractor")

_USE_DEFAULT = object()
MOST_READ = 12_000            # characters of one exchange: a final answer with its code and tables
MOST_COMPARED = 5

PROMPT = '''Below is one exchange between a person and the assistant that works on their project, or the message of a commit. Find out whether it settled something that someone who works on this project later must know, because otherwise they would do it differently or wrongly.

First say what was settled, in "outcome":
- "nothing": a question was answered, something was explained or estimated, an idea came up that nobody agreed to, thanks, small talk
- "one change": something was changed, fixed, renamed, moved or updated this once; whoever comes later sees it in the code and needs no rule
- "from now on": how something is to be done, must look or must stay from now on was said or agreed; or a repair or a mistake showed something that is still true afterwards: what the people, programs, devices or data around it need, expect or do, so that whoever makes this or something like it again has to know it

Then "rules", only for "from now on", otherwise empty: one entry for each thing, in one or two sentences that can be understood without the exchange, with its exact values, names and exceptions; never the same thing twice. What a mistake taught is written as the rule that prevents it. "why" is the reason if one is given, otherwise empty. "files" only those named.

The exchange:
'''
_TEXT = {"type": "string"}
SCHEMA = {"type": "object", "required": ["outcome", "rules"], "properties": {
    "outcome": {"type": "string", "enum": ["nothing", "one change", "from now on"]},
    "rules": {"type": "array", "items": {"type": "object", "required": ["rule", "why", "files"], "properties": {
        "rule": _TEXT, "why": _TEXT, "files": {"type": "array", "items": _TEXT}}}}}}


def _settled(llm, said: str) -> Optional[list[dict]]:
    """The rules in *said*; None when the model gave no answer that can be used."""
    parsed = llm(PROMPT + said[:MOST_READ], 700, schema=SCHEMA)
    if not isinstance(parsed, dict) or not isinstance(parsed.get("rules"), list):
        return None
    if parsed.get("outcome") != "from now on":
        return []
    return [{"decision": rule[:500], "rationale": str(r.get("why") or "").strip()[:1000], "alternatives_rejected": [],
             "files_affected": [str(f)[:300] for f in r.get("files") or []][:10], "type": "decision"}
            for r in parsed["rules"] if isinstance(r, dict) and (rule := str(r.get("rule") or "").strip())]


def _embed(decision_text: str):
    # The process singleton (one process, one model — G13).
    from src.memory.embedder import get_embedder
    vec = get_embedder().encode(decision_text, convert_to_tensor=False)
    return vec.tolist() if hasattr(vec, "tolist") else list(vec)


def run_decision_extraction(db, project_id=None, text_content: str = "", source_batch=None, origin: str = "", when=None, llm=_USE_DEFAULT) -> dict:
    """The job callable. *when*: when it was said. *llm* defaults to the background model; a stub in tests, or None to do nothing."""
    if not project_id or not (text_content or "").strip():
        return {"status": "noop"}
    if llm is _USE_DEFAULT:
        from src.workers.maintenance_agent import make_llm_decider
        # Without the usual sentence about JSON: the schema already forces the form, and with it the model saw 24 of 35 rules, without it 30, and 31
        # with the wording above; entries where none was due 1, 5 and 4 of 27 (three sets of exchanges, 2026-12-26).
        llm = make_llm_decider(system=None)
    if llm is None:
        return {"status": "no_llm"}
    rules = _settled(llm, text_content)
    if rules is None:
        logger.warning("decisions_not_read", origin=origin, project_id=str(project_id), fallback="none kept from this text")
        return {"status": "not_read"}
    pid, when = uuid.UUID(str(project_id)), datetime.fromisoformat(when) if isinstance(when, str) else when
    kept = [reconcile_and_insert(db, pid, rule, _embed(rule["decision"]), source_batch, origin=origin, when=when) for rule in rules]
    return {"status": "read", "rules": kept}


def reconcile_and_insert(db, pid, extracted: dict, embedding, source_batch=None, origin: str = "", ask_many=None, when=None) -> dict:
    """The ONLY way a decision row is written (G29): what was taken from a chat or a commit, and what a person or an agent enters by hand
    (`projects.decision_add`).

    Returns one of: duplicate (nothing written, `existing`) | superseded (it replaced `superseded`) | outdated (a later one says otherwise: kept as
    history) | both_stand (`similar`) | recorded (nothing near it). *ask_many* is the facts' question for several earlier sentences at once
    (`fact_extractor._ask_many`); tests inject it."""
    from src.api.config import settings
    when = when or datetime.now(timezone.utc)
    near = db.execute(text("""
        SELECT id, decision, decision_type, files_affected, valid_from, 1 - (embedding <=> CAST(:emb AS vector)) AS sim
        FROM decisions
        WHERE project_id = :pid AND valid_until IS NULL AND embedding IS NOT NULL AND 1 - (embedding <=> CAST(:emb AS vector)) >= :near
        ORDER BY sim DESC LIMIT :most
    """), {"emb": str(embedding), "pid": pid, "near": settings.decision_conflict_threshold, "most": MOST_COMPARED}).fetchall()

    for row in near:
        if row.sim >= settings.decision_duplicate_threshold and row.decision_type == extracted["type"] and set(row.files_affected or []) == set(extracted["files_affected"]):
            logger.info("decision_duplicate_skipped", sim=round(row.sim, 3), existing=str(row.id))
            return {"status": "duplicate", "existing": str(row.id)}

    answers, error = _compared(near, extracted["decision"], ask_many)
    for row, answer in zip(near, answers):
        # a limit the person gave is not dropped because a rule read from a chat says the same
        if answer["same_information"] and (row.decision_type == extracted["type"] or extracted["type"] == "decision"):
            logger.info("decision_duplicate_skipped", sim=round(row.sim, 3), existing=str(row.id), said_differently=True)
            return {"status": "duplicate", "existing": str(row.id)}
    against = [row for row, a in zip(near, answers) if not a["both_can_be_true"] and not a["same_information"] and a["same_item"]]

    new = _insert(db, pid, extracted, embedding, source_batch, when)
    later = max((row for row in against if row.valid_from and row.valid_from > when), key=lambda r: r.valid_from, default=None)
    if later is not None:                                     # read late: the later word stands
        new.valid_until, new.superseded_by = max(later.valid_from, when), later.id
        db.commit()
        logger.info("decision_read_late", id=str(new.id), replaced_already_by=str(later.id))
        return {"status": "outdated", "id": str(new.id), "replaced_by": str(later.id)}
    for row in against:
        db.execute(text("UPDATE decisions SET valid_until = :now, superseded_by = :new WHERE id = :old AND valid_until IS NULL"), {"now": when, "new": new.id, "old": row.id})
    for row, answer in zip(near, answers or [None] * len(near)):
        replaced = row in against
        if not replaced and answer is not None:
            continue                                          # both hold: the usual case, nothing to look back at
        db.add(ReviewQueue(item_type="decision_supersession", status="applied" if replaced else "resolved", item_content={
            "new_id": str(new.id), "old_id": str(row.id), "old_decision": row.decision, "new_decision": extracted["decision"], "similarity": round(float(row.sim), 3),
            "verdict": "superseded" if replaced else "both_stand", "answer": answer, "error": error, "undo": "review.undo(item_id)" if replaced else None}))
    db.commit()
    logger.info("decision_recorded", id=str(new.id), type=extracted["type"], origin=origin, compared=len(near), replaced=[str(r.id) for r in against])
    if against:
        return {"status": "superseded", "id": str(new.id), "superseded": str(against[0].id), "all_superseded": [str(r.id) for r in against]}
    if near:
        return {"status": "both_stand", "id": str(new.id), "similar": str(near[0].id)}
    return {"status": "recorded", "id": str(new.id), "type": extracted["type"]}


def _compared(near, newer: str, ask_many) -> tuple[list, Optional[str]]:
    """The model's answers for the decisions near the new one, and what went wrong if it gave none: then nothing is replaced (unknown is never a replacement)."""
    if not near:
        return [], None
    if ask_many is None:
        from src.workers.fact_extractor import _ask_many as ask_many
    try:
        answers = ask_many([row.decision for row in near], newer)
        if len(answers) != len(near):
            raise ValueError(f"{len(answers)} answers for {len(near)} decisions")
        return [{k: bool(a[k]) for k in ("same_information", "both_can_be_true", "same_item")} for a in answers], None
    except Exception as exc:                                  # noqa: BLE001
        logger.warning("decisions_not_compared", error=type(exc).__name__, near=len(near), fallback="both_stand")
        return [], type(exc).__name__


def _insert(db, pid, extracted: dict, embedding, source_batch, when) -> Decision:
    row = Decision(
        project_id=pid,
        decision=extracted["decision"],
        rationale=extracted["rationale"] or None,
        alternatives_rejected=extracted["alternatives_rejected"],
        files_affected=extracted["files_affected"],
        decision_type=extracted["type"],
        source_batch=uuid.UUID(str(source_batch)) if source_batch else None,
        embedding=embedding,
        valid_from=when,
    )
    db.add(row)
    db.flush()
    return row
