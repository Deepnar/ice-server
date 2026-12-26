"""Topics across chats: sorted by ICE, chosen and corrected by the person, never a limit unless chosen. Run inside disposable_database.py."""
import uuid

import pytest
from sqlalchemy import text

from src.memory.models import Conversation, EpisodicMemory
from src.services import topics
from src.services.scoping import resolve_retrieval_scope
from src.workers import topics as worker
from tests.smoke.test_chat_memory import put, seen, world  # noqa: F401
from tests.smoke.test_facts_for_apps import app, chat, learn  # noqa: F401
from tests.smoke.test_memory_for_agents import ice  # noqa: F401


AREAS = ("hotel", "database", "garden", "music", "boat")


@pytest.fixture(autouse=True)
def meanings(monkeypatch):
    """A stand-in for the encoder: words about the same area point the same way."""
    def meaning(words):
        out = [0.0] * 1024
        out[next((n for n, area in enumerate(AREAS) if area in words.casefold()), 100 + sum(map(ord, words)) % 900)] = 1.0
        return out
    monkeypatch.setattr(topics, "meaning", meaning)


def part(subject, *n, about=""):
    return {"subjects": [{"messages": list(n) or [1], "subject": subject, "about": about}]}


def message(db, chat_id):
    return str(db.query(EpisodicMemory.id).filter_by(conversation_id=uuid.UUID(chat_id)).scalar())


def make(http, name, *chats, **more):
    got = http.post("/topics", json={"name": name, "chats": list(chats), **more})
    assert got.status_code == 200, got.text
    return got.json()["id"]


def cold(db, chat_id):
    """This chat's exchanges, moved to cold storage as time does it."""
    db.execute(text("""INSERT INTO cold_storage (id, conversation_id, batch_id, raw_text, source_spans, timestamp, is_private, cluster_ids)
        SELECT e.id, conversation_id, batch_id, raw_text, source_spans, timestamp, is_private, ARRAY(SELECT cluster_id FROM episodic_cluster_links l WHERE l.episodic_id = e.id)
        FROM episodic_memory e WHERE conversation_id = :c"""), {"c": chat_id})
    db.execute(text("DELETE FROM episodic_cluster_links WHERE episodic_id IN (SELECT id FROM episodic_memory WHERE conversation_id = :c)"), {"c": chat_id})
    db.execute(text("DELETE FROM episodic_memory WHERE conversation_id = :c"), {"c": chat_id})
    db.commit()


def answers(monkeypatch, *given):
    """The background model's answers in order; what it was asked is returned."""
    asked, left = [], list(given)

    def ask(prompt, form, most):
        asked.append(prompt)
        if "name" in form["properties"] and not (left and "name" in left[0]):
            return {"name": ""}                      # asked for a name the test does not care about
        return left.pop(0)
    monkeypatch.setattr(worker, "_ask", ask)
    return asked


def test_topics_change_nothing_until_one_is_chosen(world):
    db, http, ids = world
    before = resolve_retrieval_scope(db, db.get(Conversation, uuid.UUID(ids["here"])))
    trip = make(http, "Journeys", ids["trip"])
    db.expire_all()
    assert resolve_retrieval_scope(db, db.get(Conversation, uuid.UUID(ids["here"]))) == before and seen(db, ids["here"]) == {"trip", "work", "diary"}
    assert put(http, ids["here"], subjects=[trip])["other_chats_now"] == 1 and seen(db, ids["here"]) == {"trip"}
    put(http, ids["here"], subjects=[])
    assert seen(db, ids["here"]) == {"trip", "work", "diary"}


def test_several_are_chosen_at_once_and_a_chat_always_uses_itself(world):
    db, http, ids = world
    trip, work = make(http, "Journeys", ids["trip"]), make(http, "Databases", ids["work"])
    put(http, ids["here"], subjects=[trip, work])
    assert seen(db, ids["here"]) == {"trip", "work"}
    put(http, ids["diary"], subjects=[work])
    assert seen(db, ids["diary"]) == {"diary", "work"}
    put(http, ids["here"], uses="chosen", chats=[ids["diary"]], subjects=[trip])      # chats and topics picked together: what is in either
    assert seen(db, ids["here"]) == {"diary", "trip"}
    put(http, ids["trip"], used_elsewhere=False)                                      # a topic does not open a chat kept to itself
    assert seen(db, ids["here"]) == {"diary"}


def test_named_for_one_message(world):
    db, http, ids = world
    put(http, ids["here"], uses="this_chat")
    trip = make(http, "Journeys", ids["trip"])
    scope = lambda **k: resolve_retrieval_scope(db, db.get(Conversation, uuid.UUID(ids["here"])), **k)
    from src.retrieval.orchestrator import HybridRetrievalOrchestrator
    facts = lambda s: " ".join(f.text for f in HybridRetrievalOrchestrator(db, None)._facts_leg("hotel", None, s))
    assert "Goa" in facts(scope(topics=[uuid.UUID(trip)])) and "Postgres" not in facts(scope(topics=[uuid.UUID(trip)]))
    both = facts(scope(topics=[uuid.UUID(trip)], look_in=[uuid.UUID(ids["work"])]))
    assert "Goa" in both and "Postgres" in both and "strange" not in both


def test_joined_and_parted_again_exactly(world):
    db, http, ids = world
    trip, work = make(http, "Journeys", ids["trip"]), make(http, "Databases", ids["work"])
    put(http, ids["here"], subjects=[trip])
    got = http.post(f"/topics/{trip}/join", json={"topics": [work]}).json()
    assert got["chats"] == 2 and got["joined"][0]["name"] == "Databases" and seen(db, ids["here"]) == {"trip", "work"}
    assert [t["name"] for t in http.get("/topics").json()["topics"]] == ["Journeys"]
    put(http, ids["here"], subjects=[work])                                           # chosen by the name it had: the same topic now
    assert seen(db, ids["here"]) == {"trip", "work"}
    assert http.post(f"/topics/{work}/join", json={"topics": [trip]}).status_code == 400
    assert http.post(f"/topics/{work}/part").json()["chats"] == 1
    assert seen(db, ids["here"]) == {"work"} and http.get(f"/topics/{trip}").json()["chats"] == 1


def test_split_removed_and_brought_back(world):
    db, http, ids = world
    all_ = make(http, "Hotels", ids["trip"], ids["work"], ids["diary"])
    new = http.post(f"/topics/{all_}/split", json={"name": "Dreams", "chats": [ids["diary"]]}).json()
    assert new["chats"] == 1 and new["messages"][0]["said"] == "The hotel dream was strange." and http.get(f"/topics/{all_}").json()["chats"] == 2
    assert http.post(f"/topics/{all_}/split", json={"name": "Again", "chats": [ids["diary"]]}).status_code == 400
    assert http.delete(f"/topics/{new['id']}").json()["removed"] and [t["name"] for t in http.get("/topics").json()["topics"]] == ["Hotels"]
    assert [t["name"] for t in http.get("/topics", params={"removed": True}).json()["topics"]] == ["Dreams"]
    assert http.post(f"/topics/{new['id']}/bring-back").status_code == 200 and http.get("/topics").json()["total"] == 2
    assert http.get("/topics", params={"chat_id": ids["diary"]}).json()["topics"][0]["name"] == "Dreams"


def test_refused(world):
    db, http, ids = world
    make(http, "Journeys", ids["trip"])
    put(http, ids["diary"], uses="private")
    for body, status in (({"name": " "}, 400), ({"name": "journeys"}, 400), ({"name": "x", "chats": [ids["diary"]]}, 400),
                         ({"name": "x", "messages": [str(uuid.uuid4())]}, 404), ({"name": "x", "chats": ["no"]}, 400)):
        assert http.post("/topics", json=body).status_code == status, body
    assert http.get(f"/topics/{uuid.uuid4()}").status_code == 404 and http.get("/topics").json()["total"] == 1


def sort_again(db):
    db.execute(text("DELETE FROM topic_read"))
    db.commit()


def test_ice_sorts_across_chats_and_what_the_person_said_holds(world, monkeypatch):
    db, http, ids = world
    assert topics.waiting(db) == 3
    asked = answers(monkeypatch, part("Hotel in Goa"), part("Hotel software"), part("Hotel dream"), {"name": "Hotels"})
    assert worker.run_topics(db) == dict(chats=3, sorted=3, joined=0, named=1, failed=0, left=0) and "- Hotel in Goa" in asked[3]
    listed = http.get("/topics").json()
    assert listed["waiting"] == 0 and [(t["name"], t["chats"], t["named_by_you"]) for t in listed["topics"]] == [("Hotels", 3, False)]
    assert listed["topics"][0]["about"] == "Hotel in Goa; Hotel software; Hotel dream"
    hotels = listed["topics"][0]["id"]
    # taken out: the next sorting does not put it back
    http.post(f"/topics/{hotels}/take-out", json={"chats": [ids["work"]]})
    sort_again(db)
    answers(monkeypatch, *[part("Hotel")] * 3)
    worker.run_topics(db)
    assert {m["chat"]["title"] for m in http.get(f"/topics/{hotels}").json()["messages"]} == {"trip", "diary"}
    http.post(f"/topics/{hotels}/put-in", json={"messages": [message(db, ids["work"])]})
    assert http.get(f"/topics/{hotels}").json()["chats"] == 3
    # named by the person: ICE gives it no other name
    http.patch(f"/topics/{hotels}", json={"name": "Places to sleep"})
    learn(db, db.get(Conversation, uuid.UUID(ids["here"])), "The hotel in Pune is loud.")
    answers(monkeypatch, part("Hotel in Pune"))
    assert worker.run_topics(db)["named"] == 0 and http.get(f"/topics/{hotels}").json()["exchanges"] == 4
    # removed: what is like it goes nowhere, and it is not made again
    http.delete(f"/topics/{hotels}")
    sort_again(db)
    answers(monkeypatch, *[part("Hotels again")] * 4)
    worker.run_topics(db)
    assert http.get("/topics").json()["total"] == 0 and http.get("/topics", params={"removed": True}).json()["total"] == 1


def test_a_correction_teaches(world, monkeypatch):
    """What the person put into their own topic was about boats: the next boat goes there too."""
    db, http, ids = world
    answers(monkeypatch, part("Boat"), part("Garden"), part("Music"))
    worker.run_topics(db)
    first = {m["chat"]["title"]: t["id"] for t in http.get("/topics").json()["topics"] for m in http.get(f"/topics/{t['id']}").json()["messages"]}
    boat = next(title for title, topic in first.items() if http.get(f"/topics/{topic}").json()["name"] == "Boat")
    http.delete(f"/topics/{first[boat]}")
    db.execute(text("DELETE FROM topic_parts WHERE topic_id = :t AND exchanges = '{}'"), {"t": first[boat]})
    db.commit()
    mine = make(http, "Weekends", ids[boat])
    http.post(f"/topics/{first[boat]}/bring-back")
    http.post(f"/topics/{mine}/join", json={"topics": [first[boat]]})
    learn(db, db.get(Conversation, uuid.UUID(ids["here"])), "The boat leaks.")
    answers(monkeypatch, part("A boat again"))
    worker.run_topics(db)
    assert http.get(f"/topics/{mine}").json()["chats"] == 2


def test_topics_grown_alike_become_one_unless_the_person_had_a_hand_in_both(world, monkeypatch):
    db, http, ids = world
    answers(monkeypatch, part("Garden"), part("Music"), part("Boat"))
    worker.run_topics(db)
    rows = {t["name"]: t["id"] for t in http.get("/topics").json()["topics"]}
    put(http, ids["here"], subjects=[rows["Music"]])
    db.execute(text("UPDATE topic_parts SET embedding = (SELECT embedding FROM topic_parts WHERE subject = 'Garden') WHERE subject = 'Music'"))
    db.commit()
    assert worker.join_alike(db) == 1 and http.get("/topics").json()["total"] == 2
    left = next(t for t in http.get("/topics").json()["topics"] if t["chats"] == 2)
    assert http.get(f"/chats/{ids['here']}/memory").json()["subjects"][0]["id"] == left["id"] and len(seen(db, ids["here"])) == 2     # the choice follows
    http.patch(f"/topics/{left['id']}", json={"name": "Mine"})
    http.patch(f"/topics/{rows['Boat']}", json={"name": "Also mine"})
    db.execute(text("UPDATE topic_parts SET embedding = (SELECT embedding FROM topic_parts WHERE subject = 'Garden')"))
    db.commit()
    assert worker.join_alike(db) == 0 and http.get("/topics").json()["total"] == 2


def test_a_long_chat_goes_on_with_its_subject(world, monkeypatch):
    db, http, ids = world
    monkeypatch.setattr(worker, "AT_ONCE", 1)
    for n in range(2):
        learn(db, db.get(Conversation, uuid.UUID(ids["here"])), f"Chapter {n} of the story.")
    asked = answers(monkeypatch, *[part("The story of Mira")] * 5)
    worker.run_topics(db)
    assert any("Earlier in this chat it was about: The story of Mira." in a for a in asked) and http.get("/topics").json()["topics"][0]["exchanges"] == 5


def test_what_was_said_before_is_found_for_a_new_topic(world, monkeypatch):
    db, http, ids = world
    answers(monkeypatch, part("Hotel in Goa"), part("Garden"), part("Boat"))
    worker.run_topics(db)
    mine = make(http, "Hotels", about="places I slept in")
    asked = answers(monkeypatch, {"numbers": [1, 3, 9]})
    assert worker.fill(db, mine) == dict(looked_at=3, put_in=2) and "Hotels: places I slept in" in asked[0] and "1. Hotel in Goa" in asked[0]
    got = http.get(f"/topics/{mine}").json()
    assert got["exchanges"] == 2
    http.post(f"/topics/{mine}/take-out", json={"messages": [m["id"] for m in got["messages"]]})
    answers(monkeypatch, {"numbers": [1, 2, 3]})
    worker.fill(db, mine)
    assert http.get(f"/topics/{mine}").json()["exchanges"] == 1             # what they took out stays out


def test_an_answer_that_is_none_leaves_the_chat_for_another_time(world, monkeypatch):
    db, http, ids = world
    answers(monkeypatch, {"nothing": 1}, {"subjects": []}, {"subjects": []})
    got = worker.run_topics(db)
    assert got["failed"] == 1 and got["sorted"] == 2 and topics.waiting(db) == 1 and http.get("/topics").json()["total"] == 0


def test_private_chats_are_never_read_for_topics(world, monkeypatch):
    db, http, ids = world
    for name in ("trip", "work", "diary"):
        put(http, ids[name], uses="private")
    asked = answers(monkeypatch)
    assert topics.waiting(db) == 0 and worker.run_topics(db)["chats"] == 0 and not asked


def test_old_exchanges_in_cold_storage_are_sorted_searched_and_corrected_alike(world, monkeypatch):
    db, http, ids = world
    trip = make(http, "Journeys", ids["trip"])
    cold(db, ids["trip"])
    cold(db, ids["work"])
    put(http, ids["here"], subjects=[trip])
    from src.retrieval.orchestrator import HybridRetrievalOrchestrator
    facts = lambda: " ".join(f.text for f in HybridRetrievalOrchestrator(db, None)._facts_leg("hotel", None, resolve_retrieval_scope(db, db.get(Conversation, uuid.UUID(ids["here"])))))
    assert http.get(f"/topics/{trip}").json()["messages"][0]["said"].startswith("The hotel in Goa") and "Goa" in facts() and "Postgres" not in facts()
    http.post(f"/topics/{trip}/put-in", json={"chats": [ids["work"]]})
    db.expire_all()
    assert "Postgres" in facts()
    http.post(f"/topics/{trip}/take-out", json={"chats": [ids["trip"]]})
    db.expire_all()
    assert "Goa" not in facts() and "Postgres" in facts()
    answers(monkeypatch, *[part("Music")] * 3, {"name": "Songs"})
    assert worker.run_topics(db)["sorted"] == 3 and next(t for t in http.get("/topics").json()["topics"] if t["name"] == "Songs")["exchanges"] == 3


def test_a_deleted_chat_leaves_its_topics_and_the_persons_own_stay(world, monkeypatch):
    from src.services.conversations import delete_conversation
    db, http, ids = world
    mine = make(http, "Journeys", ids["trip"])
    answers(monkeypatch, *[part("Music")] * 3, {"name": "Songs"})
    worker.run_topics(db)
    for name in ("trip", "work", "diary"):
        delete_conversation(db, ids[name], dry_run=False)
    assert [(t["id"], t["exchanges"]) for t in http.get("/topics").json()["topics"]] == [(mine, 0)]
    assert not any(db.execute(text(f"SELECT count(*) FROM {table}")).scalar() for table in ("topic_read", "topic_says"))
    assert db.execute(text("SELECT count(*) FROM topic_parts WHERE conversation_id IS NOT NULL")).scalar() == 0


def test_subjects_inside_a_chat_go_on_beside_topics(world):
    from src.services.clusters import list_subjects
    db, http, ids = world
    make(http, "Journeys", ids["trip"])
    assert list_subjects(db)["total"] == 0
    left = db.execute(text("""SELECT count(*) FROM episodic_memory e WHERE NOT EXISTS (SELECT 1 FROM episodic_cluster_links l
        JOIN context_clusters c ON c.id = l.cluster_id AND NOT c.topic WHERE l.episodic_id = e.id)""")).scalar()
    assert left == 3


def test_background_work_goes_on_while_a_model_online_writes():
    from src.workers.runtime import MaintenanceRuntime
    runtime = MaintenanceRuntime()
    runtime.generation_started(False)
    assert runtime.generation_in_flight and not runtime.answering and not runtime.stands_aside
    runtime.generation_started()
    assert runtime.answering
    runtime.generation_finished()
    runtime.generation_finished(False)
    assert not runtime.generation_in_flight and not runtime.answering


def test_a_new_encoder_reads_the_same_words(world, monkeypatch):
    """After a change of encoder the lines are embedded again from the words they were first embedded from."""
    from src.memory.reembed import RULES
    db, http, ids = world
    read = []
    kept = topics.meaning
    monkeypatch.setattr(topics, "meaning", lambda words: read.append(topics.SAME_AREA + words) or kept(words))
    answers(monkeypatch, part("Hotel", about="where to sleep"), part("Garden"), part("Boat"))
    worker.run_topics(db)
    make(http, "Mine")
    rule = RULES["topic_parts"]
    assert sorted(rule.transform(r.src) for r in db.execute(text(rule.select_sql))) == sorted(read)
