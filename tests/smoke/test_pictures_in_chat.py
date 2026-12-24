"""A picture in a chat: shown to a model that can see, put into words for one that cannot, remembered, shown again, deleted and exported. Run inside disposable_database.py."""
import base64
import json
import uuid

import pytest

from src.api import main
from src.ingestion import media
from src.memory import portability
from src.memory.models import Attachment, Document, EpisodicMemory
from src.memory.source import source_units
from src.services import attachments, conversations, uploads
from tests.smoke.test_look_again import asking  # noqa: F401
from tests.smoke.test_media import B64
from tests.smoke.test_memory_for_agents import ice  # noqa: F401

PICTURE = {"type": "image_url", "name": "cat.png", "image_url": {"url": "data:image/png;base64," + B64}}
SOUND = {"type": "input_audio", "name": "note.wav", "input_audio": {"data": B64, "format": "wav"}}


def words(text, *files):
    return [*([{"type": "text", "text": text}] if text else []), *files]


@pytest.fixture
def chat(asking, monkeypatch):  # noqa: F811
    asking.wants = False
    asking.can = {"vision"}
    monkeypatch.setattr(media, "abilities", lambda *_a: frozenset(asking.can))
    monkeypatch.setattr(attachments, "read", lambda f: {"picture": "A tabby cat on a chair.\nText in it:\n\nBISCUIT", "sound": "The vet is on Monday."}[f.kind])
    asking.last = lambda: asking.said[-1][-1]
    asking.learn = lambda: attachments.learn(asking.db, asking.db.query(EpisodicMemory).order_by(EpisodicMemory.timestamp.desc()).first(), main.classifier.embedder)
    return asking


def test_a_model_that_sees_gets_the_picture_and_the_memory_gets_its_words(chat):
    chat.ask(words("Who is this?", PICTURE))
    assert len(chat.last()["images"]) == 1 and "tabby" not in chat.last()["content"]
    row, kept = chat.db.query(EpisodicMemory).one(), chat.db.query(Attachment).one()
    assert row.raw_text == "User: Who is this?\n\nAssistant: Biscuit." and kept.says is None      # the answer never waits for the reading
    assert "tabby" in chat.learn() and chat.learn()
    assert [(u.role, u.text) for u in source_units(row)] == [("user", "Who is this?"), ("document", "[Picture: cat.png]\nA tabby cat on a chair.\nText in it:\nBISCUIT"), ("assistant", "Biscuit.")]
    [message] = chat.client.get("/chats/" + chat.chat).json()["messages"]
    [file] = message["files"]
    assert message["user"] == "Who is this?" and file["name"] == "cat.png" and "tabby" in file["says"]
    got = chat.client.get("/chats/files/" + file["id"])
    assert got.content == bytes(kept.data) and got.headers["content-type"] == "image/jpeg" and got.headers["x-content-type-options"] == "nosniff"
    assert chat.client.get("/chats/files/x").status_code == 404 == chat.client.get(f"/chats/files/{uuid.uuid4()}").status_code


def test_the_next_question_in_the_chat_sees_it_again(chat):
    chat.ask(words("Who is this?", PICTURE))
    chat.ask("And what colour is the chair?")
    assert len(chat.last()["images"]) == 1 and "cat.png, sent" in chat.last()["content"]
    chat.chat = str(uuid.uuid4())
    chat.ask("Hello")
    assert "images" not in chat.last()                                                         # another chat, and no memory leads to it


def test_a_model_that_cannot_see_is_told_what_is_in_it(chat):
    chat.can = set()
    chat.ask(words("", PICTURE))
    assert "images" not in chat.last() and "A tabby cat on a chair." in chat.last()["content"] and "You cannot see pictures yourself" in chat.last()["content"]
    row = chat.db.query(EpisodicMemory).one()
    assert "[Picture: cat.png]\nA tabby cat" in row.raw_text and row.raw_text.startswith("User: [cat.png]") and "You cannot see" not in row.raw_text
    chat.ask("And the chair?")
    assert "images" not in chat.last()


def test_sound_is_words_for_every_model(chat):
    chat.ask(words("What does it say?", SOUND))
    assert "images" not in chat.last() and "[Sound: note.wav]\nThe vet is on Monday." in chat.last()["content"]


def test_a_document_in_a_message_goes_the_documents_way(chat, tmp_path, monkeypatch):
    monkeypatch.setattr(uploads, "FOLDER", tmp_path / "uploads")
    data = base64.b64encode(b"The boiler was serviced in March.").decode()
    chat.ask(words("When was it?", {"type": "file", "file": {"filename": "boiler.txt", "file_data": data}}))
    assert "[Document: boiler.txt]\nThe boiler was serviced in March." in chat.last()["content"]
    assert chat.db.query(Document).one().filename == "boiler.txt" and not chat.db.query(Attachment).count()


def test_what_cannot_be_read_is_said_before_anything_is_answered(chat):
    got = chat.client.post("/v1/chat/completions", json=dict(model="m", messages=[dict(role="user", content=words("x", {"type": "image_url", "image_url": {"url": "http://a/b.png"}}))]))
    assert got.status_code == 400 and "web addresses" in got.text and not chat.said


def test_deleting_the_message_deletes_the_picture(chat):
    chat.ask(words("Who is this?", PICTURE))
    conversations.delete_conversation(chat.db, chat.chat)
    assert not chat.db.query(Attachment).count()


def test_an_export_carries_the_picture(chat, tmp_path):
    chat.ask(words("Who is this?", PICTURE))
    data = bytes(chat.db.query(Attachment).one().data)
    row = json.loads(json.dumps({c.name: portability._ser(getattr(chat.db.query(Attachment).one(), c.name)) for c in Attachment.__table__.columns}))
    assert portability._converter_for(Attachment.__table__.c.data)(row["data"]) == data
    assert "attachments" in {t.name for t in portability._tables()}
