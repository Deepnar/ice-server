"""What is settled in a project's chats and commits is noticed without any fixed phrase, kept once, replaced by what comes later, and goes with a message
it fits. Run inside disposable_database.py."""
import uuid
from datetime import datetime, timedelta, timezone

import pytest

from src.memory.models import CodexFact, CodexFactSource, Conversation, Decision, EpisodicMemory, Project, ReviewQueue
from src.services import projects, review
from src.workers import decision_extractor as it

NOW = datetime(2026, 5, 1, tzinfo=timezone.utc)
SAME = {"same_information": True, "both_can_be_true": True, "same_item": True}
BOTH = {"same_information": False, "both_can_be_true": True, "same_item": False}
AGAINST = {"same_information": False, "both_can_be_true": False, "same_item": True}
OTHER_THING = {**AGAINST, "same_item": False}


def towards(*parts):
    """A direction: 1 in the first number, *parts* in the next ones."""
    return [1.0, *parts] + [0.0] * (1023 - len(parts))


@pytest.fixture
def shop(empty_replay_database):
    from src.api.db import SessionLocal
    with SessionLocal() as db:
        project = Project(id=uuid.uuid4(), name="shop", slug="shop", roots=[])
        db.add(project)
        db.commit()
        yield db, project.id


def rule(words, kind="decision", files=()):
    return {"decision": words, "rationale": "", "alternatives_rejected": [], "files_affected": list(files), "type": kind}


def add(db, pid, words, vector, answers=None, days=0, **more):
    ask = (lambda earlier, newer: answers) if answers is not None else (lambda *_a: pytest.fail("asked about nothing"))
    return it.reconcile_and_insert(db, pid, rule(words, **more), vector, ask_many=ask, when=NOW + timedelta(days=days))


def current(db, pid):
    db.expire_all()
    return sorted(d.decision for d in db.query(Decision).filter_by(project_id=pid, valid_until=None))


def test_every_exchange_is_read_and_only_what_holds_from_now_on_is_kept(shop, monkeypatch):
    db, pid = shop
    monkeypatch.setattr(it, "_embed", lambda words: towards() if "K26" in words else [0.0] * 1023 + [1.0])
    read = []

    def model(answer):
        return lambda prompt, _tokens, schema: (read.append(prompt.split("The exchange:\n")[1]) or answer) if prompt.startswith(it.PROMPT) else None     # traps: not here
    rules = [{"rule": "Crates are numbered K26-001.", "why": "short", "files": ["crates.py"]}, {"rule": "Again from 001 each January.", "why": "", "files": []}, {"rule": " ", "why": "", "files": []}]
    said = "User: crates need a number\n\nAssistant: K26-001, again from 001 each January."
    assert [r["status"] for r in it.run_decision_extraction(db, pid, said, when=NOW, llm=model({"outcome": "from now on", "rules": rules}))["rules"]] == ["recorded", "recorded"]
    for outcome in ("nothing", "one change"):
        assert it.run_decision_extraction(db, pid, "thanks", llm=model({"outcome": outcome, "rules": rules})) == {"status": "read", "rules": []}
    assert it.run_decision_extraction(db, pid, "x", llm=model(None))["status"] == "not_read"
    assert read == [said, "thanks", "thanks", "x"] and current(db, pid) == ["Again from 001 each January.", "Crates are numbered K26-001."]
    row = db.query(Decision).filter_by(decision="Crates are numbered K26-001.").one()
    assert (row.rationale, row.files_affected, row.valid_from) == ("short", ["crates.py"], NOW)


def test_the_same_again_is_kept_once_and_what_contradicts_replaces(shop):
    db, pid = shop
    tabs = add(db, pid, "Tabs between the columns", towards())
    assert add(db, pid, "Tabs between the columns", towards(0.01))["status"] == "duplicate"                         # to the letter: not even asked
    assert add(db, pid, "Columns are separated by tabs", towards(0.5), [SAME])["status"] == "duplicate"
    assert add(db, pid, "The first line is name;count;price", towards(0.6), [BOTH])["status"] == "both_stand"
    assert add(db, pid, "Dates of the other file are year first", towards(0.0, 0.5), [OTHER_THING, OTHER_THING])["status"] == "both_stand"
    new = add(db, pid, "Semicolons between the columns", towards(0.0, 0.0, 0.5), [AGAINST, BOTH, BOTH], days=2)
    assert new["status"] == "superseded" and new["superseded"] == tabs["id"] and "Tabs between the columns" not in current(db, pid)
    review.undo(db, str(db.query(ReviewQueue).filter_by(status="applied").one().id))
    assert "Tabs between the columns" in current(db, pid)


def test_an_earlier_word_read_late_does_not_replace_the_later_one(shop):
    db, pid = shop
    later = add(db, pid, "Semicolons", towards(), days=9)
    late = add(db, pid, "Tabs", towards(0.5), [AGAINST], days=1)
    assert late["status"] == "outdated" and late["replaced_by"] == later["id"] and current(db, pid) == ["Semicolons"]


def test_without_an_answer_both_stand(shop):
    db, pid = shop
    add(db, pid, "Tabs", towards())
    for n, broken in enumerate(([], None)):
        out = it.reconcile_and_insert(db, pid, rule(f"Semicolons {n}"), towards(*([0.0] * n), 0.5), ask_many=lambda *_a: broken, when=NOW)
        assert out["status"] == "both_stand"
    assert len(current(db, pid)) == 3 and {r.status for r in db.query(ReviewQueue)} == {"resolved"}


def test_a_limit_the_person_gave_is_not_lost_to_a_rule_that_says_the_same(shop):
    db, pid = shop
    add(db, pid, "Never deploy from main", towards())
    assert add(db, pid, "Do not deploy from main", towards(0.5), [SAME], kind="constraint")["status"] == "both_stand"
    assert add(db, pid, "Deploy from tags, not from main", towards(0.4), [SAME, SAME])["status"] == "duplicate"


def test_what_fits_the_message_goes_with_it(shop, monkeypatch):
    db, pid = shop
    for n, words in enumerate(("Prices end in 5 cents", "Crates are numbered K26-001", "Dates are day first")):
        add(db, pid, words, [0.0] * n + [1.0] + [0.0] * (1023 - n))
    add(db, pid, "Never touch the till", [0.0] * 9 + [1.0] + [0.0] * 1014, kind="constraint")
    crates = [0.1, 1.0, 0.3] + [0.0] * 1021
    assert [d.decision for _, those in projects.settled(db, pid, crates) for d in those] == ["Crates are numbered K26-001", "Dates are day first", "Prices end in 5 cents"]
    text = projects.chat_rules(db, pid, crates)
    assert text.startswith("- Never touch the till\n\nDecided earlier in this project:\n- Crates") and projects.chat_rules(db, uuid.uuid4(), crates) == ""
    monkeypatch.setattr(projects.settings, "project_rules_tokens", 17)
    assert [d.decision for _, those in projects.settled(db, pid, crates) for d in those] == ["Crates are numbered K26-001"]


def test_a_rule_stands_under_the_words_it_came_from(shop):
    db, pid = shop
    chat, batch, hidden = Conversation(project_id=pid), uuid.uuid4(), uuid.uuid4()
    db.add(chat)
    db.flush()
    for ident, private in ((batch, False), (hidden, True)):
        db.add(EpisodicMemory(conversation_id=chat.id, batch_id=ident, raw_text="User: accountant again, " + "her excel " * 40 + "\n\nAssistant: Done.", is_private=private, context_reliance="none", idempotency_key=str(ident)))
    db.commit()
    for n, (words, source) in enumerate((("The file uses semicolons.", batch), ("Prices use a comma.", batch), ("Cakes end in 99.", hidden))):
        it.reconcile_and_insert(db, pid, dict(decision=words, rationale="", alternatives_rejected=[], files_affected=[], type="decision"),
                                [0.0] * n + [1.0] + [0.0] * (1023 - n), source, when=NOW + timedelta(minutes=n))
    lines = projects.chat_rules(db, pid).splitlines()
    assert lines[1] == "- Cakes end in 99." and lines[2].startswith('- When the person said "accountant again, her excel')
    assert lines[2].endswith(' …": Prices use a comma. The file uses semicolons.') and len(lines) == 3 and len(lines[2]) < 260


def heard(db, pid, words, vector, days, speaker="user", modality="asserted", project=True, batch=None):
    """A fact with one source, said in a chat of the project (or of none)."""
    chat = Conversation(id=uuid.uuid4(), project_id=pid if project else None)
    fact = CodexFact(id=uuid.uuid4(), text=words, text_sha256=uuid.uuid4().hex, speaker=speaker, modality=modality, embedding=vector,
                     mentioned_at=NOW + timedelta(days=days), valid_from=NOW + timedelta(days=days))
    db.add_all([chat, fact])
    db.flush()
    db.add(CodexFactSource(fact_id=fact.id, source_batch=batch or uuid.uuid4(), window_sha256="x", conversation_id=chat.id, window={}, quote=words,
                           recorded_at=fact.mentioned_at, verification={}))
    db.commit()
    return fact.id


def test_an_older_fact_shows_what_was_settled_since_whoever_said_it(shop):
    db, pid = shop
    tabs, script = heard(db, pid, "She wants tabs.", towards(), 0), heard(db, pid, "The script writes tabs.", towards(0.1), 1, speaker="assistant")
    excel = heard(db, pid, "Her Excel is German.", towards(0.2), 1)
    for left_out in (dict(days=9), dict(days=0, modality="suggested"), dict(days=0, project=False)):        # said later; nobody goes by it; another chat
        heard(db, pid, "Tabs again.", towards(), **left_out)
    semicolons = add(db, pid, "The file uses semicolons.", towards(), days=5)["id"]
    asked = []

    def model(prompt, _tokens, schema):
        asked.extend(line for line in prompt.split("Earlier sentences:\n")[1].split("\n"))
        return {"answers": [{"id": f"E{n}", "then": "", "now": "", "so": so} for n, so in enumerate(("changed", "changed", "other"), 1)]}
    assert it.mark_changed_facts(db, semicolons, model)["changed"] == [str(tabs), str(script)]
    assert asked == ["E1: She wants tabs.", "E2: The script writes tabs.", "E3: Her Excel is German."]

    line = add(db, pid, "The shopping list is one line.", towards(0.0, 2.0), days=6)["id"]
    asked.clear()
    it.mark_changed_facts(db, line, lambda *a, **k: model(*a, **k) and {"answers": []})
    assert asked == ["E1: Her Excel is German."]                                                             # the others have their answer

    def shown():
        db.expire_all()
        return {f: d.decision for f, d in it.changed_since(db, [db.get(CodexFact, i) for i in (tabs, script, excel)]).items()}
    assert shown() == {tabs: "The file uses semicolons.", script: "The file uses semicolons."}
    assert all(db.get(CodexFact, i).valid_until is None for i in (tabs, script))                             # still what was said
    add(db, pid, "The file uses commas.", towards(0.4), [AGAINST], days=7)
    assert shown() == {tabs: "The file uses commas.", script: "The file uses commas."}                       # the one that holds now
    db.query(Decision).filter_by(decision="The file uses commas.").one().valid_until = NOW + timedelta(days=8)
    db.commit()
    assert shown() == {}                                                                                     # withdrawn: nothing in its place
    assert it.mark_changed_facts(db, semicolons, lambda *_a, **_k: pytest.fail("asked about a decision no longer in force"))["status"] == "noop"


def test_without_an_answer_no_fact_is_marked(shop):
    db, pid = shop
    tabs = heard(db, pid, "She wants tabs.", towards(), 0)
    rule_id = add(db, pid, "The file uses semicolons.", towards(), days=5)["id"]
    assert it.mark_changed_facts(db, rule_id, lambda *_a, **_k: None) == {"status": "not_read", "changed": []}
    db.expire_all()
    assert db.get(CodexFact, tabs).changed_by is None


def test_the_note_stands_beside_the_fact():
    from types import SimpleNamespace as Row
    from src.retrieval.orchestrator import HybridRetrievalOrchestrator
    fact = Row(text="She wants tabs.", speaker="user", modality="asserted", mentioned_at=NOW, valid_until=None)
    show = lambda **more: HybridRetrievalOrchestrator._render_fact(None, fact, current=True, **more)          # noqa: E731
    assert show() == "[Fact; user, asserted; 2026-05-01; current] She wants tabs."
    settled = Row(decision="The file uses semicolons.", valid_from=NOW + timedelta(days=5))
    assert show(settled=settled) == "[Fact; user, asserted; 2026-05-01; changed 2026-05-06] She wants tabs. (since then settled instead: The file uses semicolons.)"


def went_wrong(*so):
    return lambda _prompt, _tokens, schema: {"answers": [{"id": f"R{n}", "happened": "the price run copied zeros", "showed": "half the shelf was free", "so": word} for n, word in enumerate(so, 1)]}


def test_a_rule_that_came_out_of_a_mistake_is_offered_as_a_trap_once_and_holds_either_way(shop):
    db, pid = shop
    zero, plain = add(db, pid, "A price of 0 means not known.", towards())["id"], add(db, pid, "Dates are written year first.", towards(0, 9))["id"]
    offered = it.offer_traps(db, [zero, plain, None], "User: why is it free?", went_wrong("went wrong", "chosen"))
    assert len(offered) == 1 and it.offer_traps(db, [zero], "again", lambda *_a, **_k: pytest.fail("asked twice")) == []
    assert "went wrong" not in projects.settled_words(db, pid) and "A price of 0" in projects.settled_words(db, pid)
    assert review.approve(db, offered[0]) == {"status": "approved"}
    assert "A price of 0 means not known. (It went wrong before: the price run copied zeros; half the shelf was free)" in projects.settled_words(db, pid)
    assert [d["type"] for d in projects.decisions_list(db, pid, "incident")] == ["incident"] and projects.trap_offers(db, pid) == []


def test_a_rule_that_no_longer_holds_is_not_asked_about(shop):
    from src.services.errors import ConflictError
    db, pid = shop
    old = add(db, pid, "Tabs.", towards())["id"]
    offered = it.offer_traps(db, [old], "x", went_wrong("went wrong"))
    add(db, pid, "Semicolons.", towards(0.6), answers=[AGAINST], days=1)
    assert projects.trap_offers(db, pid) == []
    with pytest.raises(ConflictError):
        review.approve(db, offered[0])
    db.rollback()


def test_the_command_shows_the_traps_and_asks_about_the_new_ones(shop):
    from src.api import chat_commands
    db, pid = shop
    conv = Conversation(id=uuid.uuid4(), project_id=pid)
    db.add(conv)
    db.commit()
    a, b = (add(db, pid, words, vector)["id"] for words, vector in (("One.", towards()), ("Two.", towards(0, 9))))
    it.offer_traps(db, [a, b], "x", went_wrong("went wrong", "went wrong"))
    asked = chat_commands._traps(db, conv, "", "", None)
    assert asked["outcome"] == "asked" and len(asked["ask"]["options"]) == 2 and "No traps yet." in asked["text"]
    chat_commands._yes(db, conv, "1", "", None)
    db.expire_all()
    assert [db.get(Decision, uuid.UUID(i)).decision_type for i in (a, b)] == ["incident", "decision"]
    assert sorted(r.status for r in db.query(ReviewQueue).filter_by(item_type="trap")) == ["approved", "rejected"]
    assert "One. — the price run copied zeros" in chat_commands._traps(db, conv, "", "", None)
