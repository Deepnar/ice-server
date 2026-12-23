"""An answer may ask for one more, wider look in memory; the person sees one answer. Run inside disposable_database.py."""
import asyncio
import json
import uuid

import pytest
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

from src.api import look_again, main, memory_preparation
from src.api.prompt_assembler import SAY_WHEN_ABSENT
from src.memory.models import Conversation, EpisodicMemory
from src.retrieval.orchestrator import ContextFragment, _best_of
from tests.smoke.test_memory_for_agents import ice  # noqa: F401
from tests.smoke.test_stopping import serve


def sse(words, key="content"):
    return "data: " + json.dumps({"choices": [{"index": 0, "delta": {key: words}, "finish_reason": None}]}) + "\n\n"


def read(chunks):
    wish, out = [], []

    async def run():
        async def source():
            for c in chunks:
                yield c
        async for c in look_again.answer_or_wish(source(), wish, "the question"):
            out.append(c)
    asyncio.run(run())
    return wish, "".join(out)


@pytest.mark.parametrize("words,wanted", [
    (["LOOK_IN_MEMORY: blue bike | bicycle repair | my Trek"], ["blue bike", "bicycle repair", "my Trek"]),
    (["LO", "OK_IN_", "MEMORY", ": blue", " bike\nand more talk"], ["blue bike"]),
    (["\n**LOOK_IN_MEMORY:** <blue bike>"], ["blue bike"]),
    (["LOOK_IN_MEMORY:"], ["the question"]),
    (["LOOK_IN_MEMORY: a | b | c | d"], ["a", "b", "c"])])
def test_the_wish_is_read_and_never_shown(words, wanted):
    assert read([sse(w) for w in words]) == (wanted, "")


@pytest.mark.parametrize("words", [["Hello", " there"], ["L", "ook at the bike"], ["LOOK_IN"], ["The line LOOK_IN_MEMORY: is a mark"], [""]])
def test_an_answer_comes_through_whole(words):
    chunks = [sse(w) for w in words] + ["data: [DONE]\n\n"]
    assert read(chunks) == ([], "".join(chunks))


def test_thinking_is_shown_at_once_and_a_line_cut_in_half_is_joined():
    think, answer = sse("hm", "reasoning"), sse("LOOK_IN_MEMORY: x")
    assert read([think, answer[:30], answer[30:]]) == (["x"], think)


@pytest.fixture
def asking(ice, monkeypatch):
    """A model that asks to look again when it may, and then answers."""
    answers = FastAPI()

    @answers.post("/api/chat")
    async def chat(request: Request):
        got = json.loads(await request.body())["messages"]
        ice.said.append(got)
        words = "LOOK_IN_MEMORY: tabby | kitten" if look_again.MARK in got[0]["content"] and ice.wants else "Biscuit."

        async def out():
            yield json.dumps({"message": {"role": "assistant", "content": words}, "done": False}) + "\n"
            yield json.dumps({"message": {"role": "assistant", "content": ""}, "done": True, "done_reason": "stop", "prompt_eval_count": 9, "eval_count": 3}) + "\n"
        return StreamingResponse(out(), media_type="application/x-ndjson")
    server, thread, url = serve(answers)
    monkeypatch.setattr(main.settings, "ollama_base_url", url)
    ice.wants, ice.looks = True, []

    def retrieve(self, also=(), **_k):
        ice.looks.append(([w for w, _ in also], self.max_retrieval_tokens))
        return [ContextFragment(text="The tabby is Biscuit." if also else "A dog.", source_type="fact", score=1.0, token_count=5)]
    monkeypatch.setattr(memory_preparation.HybridRetrievalOrchestrator, "retrieve", retrieve)
    monkeypatch.setattr(memory_preparation.HybridRetrievalOrchestrator, "max_retrieval_tokens", 1000, raising=False)
    monkeypatch.setattr(main.classifier, "embedder", type("E", (), {"encode": lambda *_a, **_k: __import__("numpy").array([1.0] + [0.0] * 1023)})())
    ice.chat = str(uuid.uuid4())

    def ask(message="What is my cat called?", **more):
        got = ice.client.post("/v1/chat/completions", headers={"X-ICE-Conversation-ID": ice.chat, "X-ICE-Events": "1"},
                              json=dict(model="m", stream=True, messages=[dict(role="user", content=message)], **more))
        ice.db.expire_all()
        return got.text
    ice.ask = ask
    yield ice
    server.should_exit = True
    thread.join(5)


def test_the_model_looks_again_and_the_person_gets_one_answer(asking):
    text = asking.ask()
    assert 'event: looking_again\ndata: {"for": ["tabby", "kitten"]}' in text and look_again.MARK not in text and "Biscuit." in text
    assert asking.looks == [([], 1000), (["tabby", "kitten"], 2000)]
    first, second = asking.said
    assert look_again.MARK in first[0]["content"] and look_again.MARK not in second[0]["content"]
    assert SAY_WHEN_ABSENT not in first[0]["content"] and SAY_WHEN_ABSENT in second[0]["content"]      # first look, then say it is not there
    assert "looked in memory again, for: tabby; kitten." in second[0]["content"] and "The tabby is Biscuit." in json.dumps(second)
    row = asking.db.query(EpisodicMemory).one()
    assert text.count(f'"message_id": "{row.id}"') == 2          # known to the app before it is kept
    assert row.raw_text == "User: What is my cat called?\n\nAssistant: Biscuit." and [m["text"] for m in row.memories_used] == ["The tabby is Biscuit."]


def test_with_nothing_asked_yet_deeper_says_so(asking):
    assert "nothing was asked in this chat yet" in asking.ask("/deeper") and not asking.said


def test_no_wish_no_second_search(asking):
    asking.wants = False
    assert "looking_again" not in asking.ask() and len(asking.looks) == len(asking.said) == 1


def test_asked_for_by_the_person_it_looks_wide_at_once(asking):
    asking.ask(deeper=True)
    assert asking.looks == [([], 2000)] and len(asking.said) == 1 and "You looked in memory again." in asking.said[0][0]["content"]
    asking.ask("/deeper")
    assert asking.looks[1:] == [([], 2000)] and len(asking.said) == 2 and asking.said[-1][-1]["content"].endswith("What is my cat called?")
    assert asking.db.query(EpisodicMemory).filter(EpisodicMemory.raw_text.contains("/deeper")).count() == 0
    asking.ask("/deeper what colour is it")
    assert "what colour is it" in asking.said[-1][-1]["content"] and "/deeper" not in json.dumps(asking.said[-1][-1])


def test_a_private_chat_is_not_offered_it_and_it_can_be_switched_off(asking, monkeypatch):
    asking.db.add(Conversation(id=uuid.UUID(asking.chat), memory_scope_type="none"))
    asking.db.commit()
    asking.ask()
    assert look_again.MARK not in json.dumps(asking.said[-1])
    asking.chat = str(uuid.uuid4())
    monkeypatch.setattr(main.settings, "look_again_enabled", False)
    asking.ask()
    assert look_again.MARK not in json.dumps(asking.said[-1]) and len(asking.looks) == 2


def test_another_agent_can_ask_for_the_wide_search(asking):
    got = asking.client.post("/memory/recall", json=dict(conversation_id="x", message="my cat?", deeper=["tabby"])).json()
    assert asking.looks == [(["tabby"], 2000)] and "The tabby is Biscuit." in got["text"]


def test_a_piece_two_searches_found_keeps_its_better_score():
    a, b, c = (ContextFragment(t, "episodic", s, 1, source_batch_id=t) for t, s in (("a", 0.4), ("a", 0.9), ("b", 0.5)))
    assert _best_of([a], [c, b]) == [b, c]
