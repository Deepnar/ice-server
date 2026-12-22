"""An exchange is found by any of its sentences, the assistant's too, and reaches the model whole."""
import uuid
from datetime import datetime, timezone

import numpy as np

from src.api.config import settings
from src.api.db import SessionLocal
from src.memory import pieces
from src.memory.models import Conversation, EpisodicMemory, EpisodicPiece
from src.retrieval import reranker
from src.retrieval.orchestrator import ContextFragment, HybridRetrievalOrchestrator


class Words:
    """A stand-in encoder: a text about bees points one way, any other text another."""
    def encode(self, texts, **_):
        def one(t):
            v = np.zeros(1024, dtype="float32")
            v[0 if "bees" in t.lower() else 1] = 1
            return v
        return one(texts) if isinstance(texts, str) else np.stack([one(t) for t in texts])


def stored(db, conversation, user, assistant, **more):
    turn = EpisodicMemory(id=uuid.uuid4(), conversation_id=conversation.id, batch_id=uuid.uuid4(), raw_text=f"User: {user}\n\nAssistant: {assistant}",
                          embedding=Words().encode(user).tolist(), timestamp=datetime.now(timezone.utc), idempotency_key=str(uuid.uuid4()),
                          decay_score=1.0, topic_tags=[], intent_tags=[], context_reliance="Zero_Shot", **more)
    db.add(turn)
    db.commit()
    return turn


def test_cutting_keeps_every_word_in_order_and_splits_an_endless_line():
    text = "User: one. Two?\n\nAssistant: " + "A sentence of some length here. " * 40 + "\n- a list\n" + "x" * 3000
    places = pieces.cut(text, 60)
    assert "".join("".join(text[a:b].split()) for a, b in places) == "".join(text.split())
    assert all(b - a <= 60 * 4.2 * 2.5 for a, b in places) and places == sorted(places)
    assert pieces.cut("") == pieces.cut("  \n ") == [] and pieces.cut("no stop at the end") == [(0, 18)]


def test_what_the_assistant_said_is_found_by_meaning_and_given_whole(monkeypatch):
    monkeypatch.setattr(settings, "retrieval_meaning_unit", "pieces")
    with SessionLocal() as db:
        talk = Conversation(id=uuid.uuid4())
        db.add(talk)
        db.commit()
        long = "Plain filler about nothing much. " * 60
        said = stored(db, talk, "any ideas for the garden?", f"{long}\nKeep bees by the wall.\n{long}")
        other = stored(db, talk, "and the kitchen?", long)
        hidden = stored(db, talk, "secret", "Bees again.", is_private=True)
        assert pieces.run_pending_pieces(db, embedder=Words()) > 6
        assert pieces.run_pending_pieces(db, embedder=Words()) == 0            # once is enough

        search = HybridRetrievalOrchestrator(db, Words())
        search._active_timescope = search._resolve_timescope(None)
        search._question_vector = question = Words().encode("bees").tolist()
        from src.classifier.schemas import ClassificationResult
        asked = ClassificationResult(prompt="bees", topic_tags=[], intent_tags=[], context_reliance="Long_Term_Memory", max_confidence=1.0, raw_probs=[])
        found = {f.source_batch_id: f for f in search._vector_episodic(question, asked, None)}
        assert str(hidden.id) not in found
        assert found[str(said.id)].score > 0.9 > 0.1 > found[str(other.id)].score

        read = search._nearest_pieces("bees", [found[str(said.id)]])[0]
        assert "Keep bees by the wall." in read.rerank_text and len(read.rerank_text) < len(read.text) / 3
        section = ContextFragment(text=long * 2, source_type="episodic", score=0.1, token_count=400, source_batch_id=str(said.id))
        assert "bees" not in search._nearest_pieces("bees", [section])[0].rerank_text      # not from outside the section
        little = ContextFragment(text=long[:900], source_type="episodic", score=0.1, token_count=200, source_batch_id=str(said.id))
        assert search._nearest_pieces("bees", [little]) == [little]                        # nothing to save, so read whole
        summary = ContextFragment(text="In short, the garden. " * 120, source_type="episodic", score=0.1, token_count=200, source_batch_id=str(said.id))
        assert "Keep bees by the wall." in search._nearest_pieces("bees", [summary])[0].rerank_text
        ranked, done = reranker.rerank("bees", [read], scorer=lambda pairs: [3.0 for _ in pairs])
        assert done and ranked[0].text == read.text and ranked[0].score == 3.0

        db.delete(said)
        db.commit()
        assert not db.query(EpisodicPiece).filter_by(turn_id=said.id).count()


def test_an_exchange_whose_short_text_was_not_scored_is_still_given_whole():
    piece = ContextFragment(text="the whole exchange", source_type="episodic", score=0.1, token_count=3, rerank_text="short")
    other = ContextFragment(text="another", source_type="episodic", score=0.1, token_count=1)
    ranked, _ = reranker.rerank("q", [piece, other], scorer=lambda pairs: [None, 1.0])
    assert [f.text for f in ranked] == ["another", "the whole exchange"]


def test_the_best_exchanges_are_read_whole_and_the_rest_stay_below_them(monkeypatch):
    monkeypatch.setattr(settings, "retrieval_rerank_whole_top", 2)
    given = [ContextFragment(text=f"whole {n}", source_type="episodic", score=0.1, token_count=2, rerank_text=f"short {n}") for n in range(4)]
    fact = ContextFragment(text="a fact", source_type="codex", score=0.1, token_count=2)
    says = {"short 0": 5.0, "short 1": 4.0, "short 2": 3.0, "short 3": -9.0, "whole 0": 0.5, "whole 1": 2.0, "a fact": 1.0}
    ranked, _ = reranker.rerank("q", [*given, fact], scorer=lambda pairs: [says[t] for _, t in pairs])
    assert [(f.text, f.score) for f in ranked] == [("whole 1", 2.0), ("a fact", 1.0), ("whole 0", 0.5), ("whole 2", 0.5), ("whole 3", -9.0)]
    assert not any(f.rerank_text for f in ranked)


def test_whether_memory_is_needed_is_judged_by_texts_read_whole(monkeypatch):
    whole = "x" * 900
    given = [ContextFragment(text=whole, source_type="episodic", score=0.1, token_count=2, rerank_text="short")]
    search = HybridRetrievalOrchestrator(None, Words())
    monkeypatch.setattr(search, "_nearest_pieces", lambda prompt, fragments: fragments)
    monkeypatch.setattr(reranker, "score_pairs", lambda pairs: [7.0 if t == "short" else -1.0 for _, t in pairs])
    search._rerank("q", None, given)
    assert search.last_rerank_top == -1.0


def test_the_papers_way_is_one_setting_away(monkeypatch):
    monkeypatch.setattr(settings, "retrieval_rerank_pieces", 0)
    given = [ContextFragment(text="t", source_type="episodic", score=1, token_count=1, source_batch_id=str(uuid.uuid4()), covers_entire_source=True)]
    assert HybridRetrievalOrchestrator(None, Words())._nearest_pieces("q", given) == given
