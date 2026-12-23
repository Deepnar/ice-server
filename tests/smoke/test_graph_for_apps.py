"""/graph: an app lists, draws, renames, merges and splits the things ICE knows, and recall follows. Run inside disposable_database.py."""
import uuid

import pytest

from src.memory import embedder
from src.memory.models import CodexEntity, CodexFact, CodexFactEntity, ReviewQueue
from tests.smoke.test_facts_for_apps import app, chat, learn, recalled  # noqa: F401


class Encoder:
    def encode(self, words, **_):
        import numpy as np
        one = np.zeros(1024)
        one[hash(str(words)) % 1024] = 1.0
        return one if isinstance(words, str) else np.stack([self.encode(w) for w in words])


@pytest.fixture
def world(app, monkeypatch):
    """Three things and you: Biscuit the cat (also written "the cat"), Mumbai, Deepa."""
    db, http = app
    monkeypatch.setattr(embedder, "get_embedder", lambda: Encoder())
    ids = {}
    for name, alias in (("user", "user"), ("biscuit", "Biscuit"), ("cat", "the cat"), ("mumbai", "Mumbai")):
        row = CodexEntity(canonical_name=name, aliases=[alias], entity_type="entity", source="conversation", properties={"merge_key": name})
        db.add(row)
        db.flush()
        ids[name] = str(row.id)
    db.add(CodexEntity(canonical_name="shop:src.pay", entity_type="module", source="static_analysis"))
    db.commit()
    pets = chat(db, "pets")

    def tell(sentence, relation="", **roles):
        fact = learn(db, pets, sentence)
        db.query(CodexFact).filter_by(id=uuid.UUID(fact)).update({"relation": relation})
        for role, name in roles.items():
            db.add(CodexFactEntity(fact_id=uuid.UUID(fact), entity_id=uuid.UUID(ids[name]), role=role))
        db.commit()
        return fact
    tell("The user adopted Biscuit in Mumbai.", "adopted", subject="user", object="biscuit", mention="mumbai")
    tell("The user feeds the cat at six.", "feeds", subject="user", object="cat")
    tell("Biscuit is afraid of thunder.", subject="biscuit")
    return db, http, ids, tell


def page(http, entity):
    got = http.get(f"/graph/entities/{entity}")
    assert got.status_code == 200, got.text
    return got.json()


def test_the_list_is_by_facts_searches_names_and_leaves_code_out(world):
    _, http, ids, _ = world
    got = http.get("/graph/entities").json()
    assert got["total"] == 4 and [(e["name"], e["kind"], e["facts"]) for e in got["entities"]] == [
        ("Biscuit", "thing", 2), ("user", "you", 2), ("the cat", "thing", 1), ("Mumbai", "thing", 1)]
    assert [e["id"] for e in http.get("/graph/entities", params={"search": "bisc"}).json()["entities"]] == [ids["biscuit"]]
    assert http.get("/graph/entities", params={"search": "%"}).json()["total"] == 0
    assert http.get("/graph/entities", params={"offset": 10}).json() == {"total": 4, "entities": []}


def test_the_picture_joins_things_that_share_a_fact(world):
    _, http, ids, _ = world
    got = http.get("/graph").json()
    lines = {frozenset((x["a"], x["b"])): x for x in got["links"]}
    assert {n["id"] for n in got["nodes"]} == set(ids.values()) and len(lines) == 4
    adopted = lines[frozenset((ids["user"], ids["biscuit"]))]
    assert adopted["facts"] == 1 and adopted["says"] == [{"subject": ids["user"], "words": "adopted"}]
    assert lines[frozenset((ids["biscuit"], ids["mumbai"]))]["says"] == []
    near = http.get("/graph", params={"around": ids["mumbai"], "limit": 3}).json()
    assert {n["id"] for n in near["nodes"]} == {ids["mumbai"], ids["user"], ids["biscuit"]}


def test_a_removed_fact_leaves_the_page_and_the_picture(world):
    _, http, ids, tell = world
    fact = tell("The cat moved to Mumbai.", "moved to", subject="cat", object="mumbai")
    assert page(http, ids["cat"])["facts_total"] == 2
    http.delete(f"/facts/{fact}")
    assert page(http, ids["cat"])["facts_total"] == 1
    assert not [x for x in http.get("/graph").json()["links"] if {x["a"], x["b"]} == {ids["cat"], ids["mumbai"]}]


def test_a_new_name_is_kept_beside_the_old_one_and_both_are_understood(world):
    from src.memory.facts import resolve_entity
    db, http, ids, _ = world
    got = http.put(f"/graph/entities/{ids['biscuit']}", json={"name": "Biskit", "note": "Vet says no milk."}).json()
    assert (got["name"], got["note"]) == ("Biskit", "Vet says no milk.") and "Biscuit" in got["also_called"]
    db.expire_all()
    for name in ("Biscuit", "biskit"):
        assert str(resolve_entity(db, name, embedder=Encoder()).id) == ids["biscuit"]
    assert http.put(f"/graph/entities/{ids['cat']}", json={"name": "BISCUIT"}).status_code == 409
    assert http.put(f"/graph/entities/{ids['user']}", json={"name": "Boss"}).status_code == 400
    assert http.put(f"/graph/entities/{ids['cat']}", json={"name": "user"}).status_code == 400
    assert http.put(f"/graph/entities/{ids['cat']}", json={"name": "42"}).status_code == 400


def test_two_that_are_one_become_one_and_can_be_split_again(world):
    db, http, ids, _ = world
    got = http.post(f"/graph/entities/{ids['cat']}/merge", json={"into": ids["biscuit"]}).json()
    assert got["id"] == ids["biscuit"] and got["facts_total"] == 3 and [m["by"] for m in got["merged"]] == ["you"]
    assert "the cat" in got["also_called"] and page(http, ids["cat"])["id"] == ids["biscuit"]
    assert "feeds the cat" in recalled(db, "What about Biscuit?")
    assert http.post(f"/graph/entities/{ids['cat']}/merge", json={"into": ids["biscuit"]}).status_code == 400

    http.put(f"/graph/entities/{ids['biscuit']}", json={"note": "Written after the merge.", "name": "Biskit"})
    merge = got["merged"][0]["merge"]
    done = http.post(f"/graph/entities/{ids['biscuit']}/split", json={"merge": merge}).json()
    assert done["entity"]["facts_total"] == 2 and done["split_off"]["name"] == "the cat" and done["split_off"]["facts_total"] == 1
    assert done["entity"]["note"] == "Written after the merge." and done["entity"]["also_called"][0:1] == ["Biscuit"] and "the cat" not in done["entity"]["also_called"]
    assert http.post(f"/graph/entities/{ids['biscuit']}/split", json={"merge": merge}).status_code in (404, 409)
    db.expire_all()
    assert [r.status for r in db.query(ReviewQueue).filter_by(item_type="entity_merge")] == ["undone"]


def test_a_name_can_be_merged_into_you_but_you_into_nothing(world):
    _, http, ids, _ = world
    assert http.post(f"/graph/entities/{ids['user']}/merge", json={"into": ids["cat"]}).status_code == 400
    assert http.post(f"/graph/entities/{ids['mumbai']}/merge", json={"into": ids["user"]}).json()["kind"] == "you"


def test_a_merge_ice_made_can_be_split_and_is_not_made_again(world):
    from src.workers.codex_ops import merge_entities
    from src.workers.maintenance_agent import _detect_duplicate_entities
    db, http, _, _ = world
    ours, twin = (CodexEntity(canonical_name=n, aliases=[n], entity_type="entity", source="conversation", properties={"merge_key": n}) for n in ("qwen3-8b", "qwen3:8b"))
    db.add_all([ours, twin])
    db.commit()
    keep, pair = str(ours.id), {str(twin.id), str(ours.id)}
    offered = [{i.payload["keep_id"], i.payload["absorb_id"]} for i in _detect_duplicate_entities(db, 20)]
    assert pair in offered
    merge_entities(db, ours.id, twin.id, agent_run_id=str(uuid.uuid4()))
    made = page(http, keep)["merged"]
    assert [m["by"] for m in made] == ["ice"]
    assert http.post(f"/graph/entities/{keep}/split", json={"merge": made[0]["merge"]}).status_code == 200
    db.expire_all()
    assert pair not in [{i.payload["keep_id"], i.payload["absorb_id"]} for i in _detect_duplicate_entities(db, 20)]


def test_what_was_deleted_code_and_nonsense_are_not_found(world):
    db, http, ids, _ = world
    db.query(CodexEntity).filter_by(id=uuid.UUID(ids["cat"])).update({"properties": {"deleted_reason": "source_deleted"}})
    db.commit()
    code = db.query(CodexEntity).filter_by(source="static_analysis").one()
    for gone in (ids["cat"], str(code.id), str(uuid.uuid4())):
        assert http.get(f"/graph/entities/{gone}").status_code == 404
    assert http.get("/graph/entities/7").status_code == 400
    assert ids["cat"] not in {e["id"] for e in http.get("/graph/entities").json()["entities"]}
