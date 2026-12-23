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


# ── the replay: everything findable first, then learned from, and nothing lost on the way ──

@pytest.fixture
def replay(empty_replay_database, monkeypatch):
    """The engine with its real storing and a stand-in for the learning that says what it saw."""
    from datetime import timedelta

    from src.api import db as database
    from src.memory.models import EpisodicMemory, IdempotencyKey, ImportRun
    from src.workers import post_flight
    from src.workers.idempotency import job_key
    db, seen = database.SessionLocal(), []
    monkeypatch.setattr("src.workers.clustering.run_cluster_assignment", lambda *_a, **_k: None)
    monkeypatch.setattr("src.workers.conversation_summary.run_conversation_summaries", lambda *_a, **_k: None)
    monkeypatch.setattr("src.workers.batch_summarizer.batch_summarize", lambda *_a, **_k: None)

    clock = [0]                         # one tick for storing an exchange, one for learning from it
    monkeypatch.setattr(importer, "time", type("T", (), {"monotonic": lambda: clock[0], "sleep": lambda _s: None}))

    def encode(*_a, **_k):
        clock[0] += 1
        return [1.0] + [0.0] * 1023

    def learn(batch_id, prompt, **_k):
        clock[0] += 1
        seen.append((prompt, db.query(EpisodicMemory).count()))
        db.add(IdempotencyKey(key=job_key("post_flight", batch_id)))
        db.commit()
    monkeypatch.setattr(post_flight, "evaluate_turn", learn)
    start = datetime(2026, 5, 1, tzinfo=timezone.utc)
    chats = [formats.NormalizedConversation("test", f"c{c}", f"Chat {c}", [formats.NormalizedTurn(role, f"{role} {c}.{i}", start + timedelta(days=c, minutes=i))
             for i in range(3) for role in ("user", "assistant")]) for c in range(2)]
    run = ImportRun(source_path="x", source_format="zip", policy="hybrid", total_conversations=2, total_turns=6)
    db.add(run)
    db.commit()

    def go(**more):
        report = importer.import_conversations(db, None, chats, run_id=run.id, embedder=type("E", (), {"encode": encode})(), **{k: clock[0] + v for k, v in more.items()})
        db.refresh(run)
        return report
    yield go, seen, run, db, learn
    db.close()


def test_everything_is_stored_before_anything_is_learned_and_the_order_stays(replay):
    go, seen, run, *_ = replay
    assert go()["complete"] and run.done_turns == 6 and run.done_conversations == 2
    assert seen == [(f"user {c}.{i}", 6) for c in range(2) for i in range(3)]


def test_progress_goes_on_over_the_slices_and_nothing_is_learned_twice(replay):
    go, seen, run, *_ = replay
    done = [run.done_turns]
    while not go(deadline=1)["complete"]:       # room for two exchanges a slice
        done.append(run.done_turns)
        assert len(done) < 12
    done.append(run.done_turns)
    assert done == sorted(done) and done[-1] == 6 and {2, 4} <= set(done)
    assert [p for p, _ in seen] == [f"user {c}.{i}" for c in range(2) for i in range(3)] and run.skipped_conversations == 0


def test_a_person_coming_back_stops_it_without_losing_the_exchange(replay, monkeypatch):
    from src.workers import post_flight
    from src.workers.runtime import JobYielded
    go, seen, run, _, learn = replay
    calls = []

    def back(prompt, **more):
        calls.append(prompt)
        if len(calls) == 2:
            raise JobYielded("user returned")
        learn(prompt=prompt, **more)
    monkeypatch.setattr(post_flight, "evaluate_turn", back)
    with pytest.raises(JobYielded):
        go()
    assert run.failed_turns == 0 and go()["complete"]
    assert run.done_turns == 6 and run.failed_turns == 0 and [p for p, _ in seen] == [f"user {c}.{i}" for c in range(2) for i in range(3)]


def test_habits_are_read_from_the_sitting_as_it_was(replay, monkeypatch):
    from src.api import db as database
    from src.memory.models import EpisodicMemory
    from src.workers import procedural_extractor as habits
    go, _, _, db, _ = replay
    go()
    monkeypatch.setattr(settings, "procedural_min_session_turns", 3)
    monkeypatch.setattr(habits, "SessionLocal", database.SessionLocal)
    said = []
    monkeypatch.setattr(habits.logger, "bind", lambda **_k: type("L", (), {n: lambda _s, event, _n=n, **k: said.append((event, k.get("turns"))) for n in ("info", "warning", "error")})())
    first, second, _third = db.query(EpisodicMemory).order_by(EpisodicMemory.timestamp).limit(3).all()
    for turn in (first, second):
        habits.extract_procedural(str(turn.batch_id))
    assert said == [("procedural_session_too_short", 1), ("procedural_session_too_short", 2)]


def test_only_the_chosen_chats_come_in(empty_replay_database, tmp_path):
    from src.api import db as database
    from src.memory.models import ImportRun
    from src.services import ingestion
    from src.services.errors import ValidationError
    path = pack(tmp_path, {"a/My Activity.html": PAGE, "conversations.json": (FIXTURES / "claude_export.json").read_text()})
    sent = []
    runtime = type("R", (), {"enqueue": lambda _s, name, **k: sent.append((name, k))})()
    with database.SessionLocal() as db:
        chats = ingestion.start_import(db, path, dry_run=True)["chats"]
        assert [(c["title"], c["exchanges"]) for c in chats] == [("Hello", 2), ("And the second?", 1), ("zetaconv", 2)] and all(c["from"] <= c["to"] for c in chats)
        run = ingestion.start_import(db, path, only=[chats[1]["key"]], runtime=runtime)
        assert run["total_conversations"] == run["total_turns"] == 1 and sent[0][0] == "import_replay"
        kept = db.query(ImportRun).one()
        assert [c.title for c in importer._build_source(kept.source_path, kept.source_format, kept.report["only"])[0]] == ["And the second?"]
        with pytest.raises(ValidationError, match="1 of the chosen"):
            ingestion.start_import(db, path, only=["gemini:never"])


def test_an_import_cut_off_by_a_restart_goes_on(empty_replay_database):
    from src.api import db as database
    from src.memory.models import ImportRun
    from src.workers.recovery import requeue_unprocessed
    with database.SessionLocal() as db:
        db.add_all([ImportRun(source_path="x", source_format="zip", policy="hybrid", status=s) for s in ("running", "completed")])
        db.commit()
        wanted = str(db.query(ImportRun.id).filter_by(status="running").scalar())
    sent = []
    requeue_unprocessed(database.SessionLocal, type("R", (), {"enqueue": lambda _s, name, **k: sent.append((name, k["import_id"]))})())
    assert sent == [("import_replay", wanted)]
