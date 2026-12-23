"""The files people get from ChatGPT, Claude, DeepSeek and Gemini, as they get them."""
import json
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import pytest

from src.api.config import settings
from src.ingestion import formats, gemini, importer

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures" / "ingestion"


def cell(prompt, when, answer, files="", product="Gemini Apps"):
    return (f'<div class="outer-cell mdl-cell"><div class="mdl-grid"><div class="header-cell"><p class="mdl-typography--title">{product}<br></p></div>'
            f'<div class="content-cell mdl-cell mdl-typography--body-1">{prompt}<br>{files}{when}<br>{answer}<br></div>'
            '<div class="content-cell mdl-typography--body-1 mdl-typography--text-right"></div><div class="content-cell">Products:<br> Gemini Apps</div></div></div>')


def page(*cells):
    return "<html><head><style>.a{}</style></head><body><div class='mdl-grid'>" + "".join(cells) + "</div></body></html>"


# Newest first, as Google writes it.
PAGE = page(
    cell("Prompted\xa0And the second?", "2 Jul 2026, 09:00:00 IST", "<p>Later.</p>"),
    cell("Cleared a chat", "1 Jul 2026, 20:15:00 IST", "<p>Details</p>"),
    cell("Prompted\xa0How do I sort &lt;b&gt; tags?\n    keep\n  spaces", "1 Jul 2026, 20:10:00 IST",
         '<h3>Sorting</h3><p>Use <code>sorted</code> &amp; <strong>care</strong>:</p><pre><code class="language-python">for a in b:\n    print("&lt;p&gt;")\n</code></pre>'
         "<ul><li><p>one</p></li><li>two<ul><li>inner</li></ul></li></ul><table><tr><th>a</th><th>b</th></tr><tr><td>1</td><td>2</td></tr></table>",
         files="Attached 1 file.<br>-\xa0<a href='notes-1f.pdf'>notes.pdf</a><br>"),
    cell("Prompted\xa0Hello", "1 Jul 2026, 20:00:00 IST", "<p>Hi.</p>"))


def write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return str(path)


def pack(tmp_path, files, name="export.zip"):
    with zipfile.ZipFile(tmp_path / name, "w", zipfile.ZIP_DEFLATED) as z:
        for inside, content in files.items():
            z.writestr(inside, content)
    return str(tmp_path / name)


def test_a_gemini_page_becomes_chats_again(tmp_path):
    kind, chats = formats.normalize_file(write(tmp_path, "My Activity.html", PAGE))
    assert kind == "gemini" and [[t.role for t in c.turns] for c in chats] == [["user", "assistant"] * 2, ["user", "assistant"]]
    first = chats[0]
    assert first.title == "Hello" and first.turns[0].ts == datetime(2026, 7, 1, 14, 30, tzinfo=timezone.utc)
    assert first.turns[2].text == "How do I sort <b> tags?\n    keep\n  spaces\n\n[Files sent: notes.pdf]"
    assert first.turns[3].text == ('### Sorting\n\nUse `sorted` & **care**:\n\n```python\nfor a in b:\n    print("<p>")\n```\n\n'
                                   "- one\n- two\n  - inner\n\n| a | b |\n|---|---|\n| 1 | 2 |")


def test_the_same_from_json_and_the_chat_keeps_its_identity_when_it_grows(tmp_path):
    def entry(prompt, time, answer):
        return dict(header="Gemini Apps", title=f"Prompted {prompt}", time=time, products=["Gemini Apps"], safeHtmlItem=[dict(html=answer)])
    old = [entry("two", "2026-07-01T14:40:00.123Z", "<p>b</p>"), entry("one", "2026-07-01T14:30:00Z", "<p>a</p>")]
    kind, before = formats.normalize_file(write(tmp_path, "MyActivity.json", json.dumps(old)))
    after = formats.normalize_file(write(tmp_path, "Later.json", json.dumps([entry("three", "2026-07-01T14:50:00Z", "<p>c</p>"), *old])))[1]
    assert kind == "gemini" and [t.text for t in before[0].turns] == ["one", "a", "two", "b"]
    assert len(after) == 1 and len(after[0].turns) == 6 and after[0].source_id == before[0].source_id


@pytest.mark.parametrize("when, utc", [
    ("Jul 1, 2026, 8:10:00\u202fPM PDT", "2026-07-02T03:10:00+00:00"), ("1 Jul 2026, 20:10:00 GMT+2", "2026-07-01T18:10:00+00:00"),
    ("Jul 1, 2026, 8:10:00 PM GMT-05:30", "2026-07-02T01:40:00+00:00"), ("1 Jul 2026, 20:10:00 CEST", "2026-07-01T18:10:00+00:00"), ("03/04/2026, 20:10:00 IST", None), ("at 20:10:00 on 1 Jul 2026 I asked it to call the shop for me again", None)])
def test_times_are_read_or_left_never_guessed(when, utc):
    at = gemini._when(when)
    assert (at.isoformat() if at else None) == utc


def test_a_page_whose_times_cannot_be_read_says_what_to_do(tmp_path):
    with pytest.raises(ValueError, match="JSON"):
        formats.normalize_file(write(tmp_path, "a.html", page(cell("Prompted Hi", "2026年7月1日 20:10:00", "<p>x</p>"))))


def test_an_export_in_another_language_keeps_the_whole_prompt(tmp_path):
    entries = [dict(header="Gemini Apps", title=f"Du hast gefragt: {w}", time=f"2026-07-01T14:3{i}:00Z", safeHtmlItem=[dict(html="<p>ja</p>")]) for i, w in enumerate("ab")]
    chats = formats.normalize_file(write(tmp_path, "MeineAktivitäten.json", json.dumps(entries)))[1]
    assert [t.text for t in chats[0].turns if t.role == "user"] == ["Du hast gefragt: a", "Du hast gefragt: b"]


def test_a_zip_is_read_whatever_its_files_are_called(tmp_path):
    chatgpt = json.loads((FIXTURES / "chatgpt_export.json").read_text())
    second = [{**chatgpt[0], "conversation_id": "another", "id": "another", "title": "Part two"}]
    path = pack(tmp_path, {
        "x/conversations-000.json": json.dumps(chatgpt), "x/conversations-001.json": json.dumps(second), "x/copy/all.json": json.dumps(chatgpt + second),
        "x/user.json": '{"id": "u"}', "x/feedback.json": "[]", "x/broken.json": "{", "x/bytes.json": b"\xff\xfe\x00", "x/chat.html": "<html>viewer</html>", "x/notes.txt": "Me: hi",
        "Takeout/My Activity/Gemini Apps/My Activity.html": PAGE, "claude/conversations.json": (FIXTURES / "claude_export.json").read_text(),
        "Takeout/My Activity/YouTube/My Activity.html": page(cell("Watched a video", "1 Jul 2026, 20:00:00 IST", "x", product="YouTube"))})
    assert formats.detect_format(path) == "zip"
    chats, exchanges = importer._build_source(path, "zip")
    assert sorted(c.provider for c in chats) == ["chatgpt"] * (len(chatgpt) + 1) + ["claude"] + ["gemini"] * 2
    assert exchanges == sum(len(importer._merge_and_pair(c.turns)[0]) for c in chats)


@pytest.mark.parametrize("files", [{"photo.png": b"x"}, {"a.json": '{"id": 1}'}, {}])
def test_a_zip_without_chats_is_refused_in_words(tmp_path, files):
    with pytest.raises(ValueError, match="No chats ICE can read"):
        formats.normalize_file(pack(tmp_path, files))


def test_a_zip_that_unpacks_to_too_much_is_stopped(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "import_unpacked_max_mb", 1)
    path = pack(tmp_path, {f"{i}.json": "[" + " " * 700_000 + "]" for i in range(3)})
    assert Path(path).stat().st_size < 10_000
    with pytest.raises(ValueError, match="larger than 1 MB"):
        formats.normalize_file(path)


def test_an_app_sends_the_zip_and_the_chats_are_there_with_their_names(empty_replay_database, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from src.api import db as database
    from src.api.main import app
    from src.memory.models import EpisodicMemory
    from src.services import uploads
    from src.workers import post_flight
    monkeypatch.setattr(uploads, "FOLDER", tmp_path / "uploads")
    monkeypatch.setattr(post_flight, "evaluate_turn", lambda **_k: None)
    monkeypatch.setattr("src.workers.clustering.run_cluster_assignment", lambda *_a, **_k: None)
    monkeypatch.setattr("src.workers.conversation_summary.run_conversation_summaries", lambda *_a, **_k: None)
    monkeypatch.setattr("src.workers.batch_summarizer.batch_summarize", lambda *_a, **_k: None)
    monkeypatch.setattr(importer, "_lazy_embedder", lambda: type("E", (), {"encode": lambda *_a, **_k: [1.0] + [0.0] * 1023})())
    client = TestClient(app, base_url="http://localhost:8000")
    body = Path(pack(tmp_path, {"Takeout/My Activity/Gemini Apps/My Activity.html": PAGE})).read_bytes()

    def send(**more):
        return client.post("/upload/import", params=dict(filename="takeout.zip", **more), content=body)
    seen = send(dry_run=True).json()
    assert seen["from"] == {"gemini": 2} and seen["total_conversations"] == 2 and seen["total_turns"] == 3
    done = send().json()
    assert done["status"] == "completed" and done["done_turns"] == done["total_turns"] == 3
    chats = client.get("/chats").json()
    chats = chats if isinstance(chats, list) else chats["chats"]
    assert {c["title"] for c in chats} == {"Hello", "And the second?"}
    assert send().json()["skipped_conversations"] == 2
    with database.SessionLocal() as db:
        assert db.query(EpisodicMemory).count() == 3
    bad = client.post("/upload/import", params=dict(filename="a.zip"), content=Path(pack(tmp_path, {"a.json": "{}"}, "b.zip")).read_bytes())
    assert bad.status_code == 400 and "No chats ICE can read" in bad.text
