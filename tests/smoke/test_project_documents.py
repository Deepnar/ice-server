"""A project's own documents: cut at headings with the right line, read again when they change, found only inside the project. Run inside disposable_database.py."""
import subprocess

import pytest

from src.api.config import settings
from src.coding import project_documents
from src.coding.project_documents import cut
from src.memory.models import Project, ProjectPassage

GUIDE = """---
title: x
---
# Larder

## Prices

Prices are rounded up to five cents.

```sh
# not a heading
ls
```

## Scanner

### Old model

It reads slowly.
"""


def test_a_passage_begins_at_a_heading_and_knows_its_line():
    got = cut(GUIDE, tokens=12)
    assert [(line, above) for line, above, _ in got if not above.startswith("Larder › Prices")] == [(1, ""), (17, "Larder › Scanner › Old model")]
    assert got[1][:2] == (6, "Larder › Prices") and "not a heading" in "".join(w for _, a, w in got if a == "Larder › Prices")
    assert len(cut(GUIDE)) == 2                                                          # small parts of one chapter stay together
    assert cut("") == cut("# Only a title\n") == []


def test_other_ways_to_write_a_heading():
    assert [(n, a) for n, a, _ in cut("Title\n=====\n\nabc\n\nPart\n----\n\ndef\n", tokens=5)] == [(1, "Title"), (6, "Title › Part")]
    assert [(n, a) for n, a, _ in cut("Title\n=====\n\nabc\n\nPart\n~~~~\n\ndef\n", ".rst", 5)] == [(1, "Title"), (6, "Title › Part")]
    assert [(n, a) for n, a, _ in cut("= Title\n\nabc\n\n== Part\n\ndef\n", ".adoc", 5)] == [(1, "Title"), (5, "Title › Part")]
    assert [(n, a) for n, a, _ in cut("* Title\nabc\n** Part\ndef\n", ".org", 5)] == [(1, "Title"), (3, "Title › Part")]


def test_every_part_of_a_long_table_has_its_first_lines_and_nothing_is_lost():
    rows = [f"| shelf {n} | goods number {n} |" for n in range(60)]
    got = cut("\n".join(["# Shelves", "", "| shelf | goods |", "|---|---|", *rows]), tokens=100)
    assert len(got) > 3 and all("| shelf | goods |\n|---|---|\n" in words for _, _, words in got)
    lines = [line for _, _, words in got for line in words.splitlines()]
    assert [line for line in lines if line in rows] == rows
    assert all(rows[line - 5] in words for line, _, words in got[1:])


class Letters:
    """Stands in for the embedder: how often each letter stands in the text. Counts what it is asked."""
    asked = 0

    def encode(self, texts, **_):
        Letters.asked += len(texts)
        return [[text.lower().count(chr(97 + n)) + 0.01 for n in range(26)] + [0.0] * 998 for text in texts]


@pytest.fixture
def project(db, tmp_path):
    root = tmp_path / "larder"
    (root / "docs").mkdir(parents=True)
    (root / "README.md").write_text("# Larder\n\nCounts what is on the shelves.\n")
    (root / "docs/guide.md").write_text(GUIDE)
    (root / "secret.md").write_text("the safe is 1234")
    (root / ".gitignore").write_text("secret.md\n")
    (tmp_path / "outside.md").write_text("outside")
    (root / "docs/link.md").symlink_to(tmp_path / "outside.md")
    git(root, "init", "-q")
    save(root)
    project_documents._seen.clear()
    project_documents._looked.clear()
    Letters.asked = 0
    one = Project(name="larder", slug="larder", roots=[str(root)], settings={})
    db.add(one)
    db.commit()
    yield one, root
    db.rollback()
    db.query(Project).delete()                                                           # its passages go with it
    db.commit()


def git(root, *words):
    subprocess.run(["git", *words], cwd=root, check=True, capture_output=True)


def save(root):
    git(root, "add", "-A")
    git(root, "-c", "user.name=a", "-c", "user.email=a@localhost", "commit", "-qm", "x", "--date", "2025-03-04T10:00:00Z")


@pytest.fixture
def db():
    from src.api.db import SessionLocal
    session = SessionLocal()
    yield session
    session.close()


def paths(db):
    db.expire_all()
    return sorted({p for (p,) in db.query(ProjectPassage.path)})


def test_the_files_are_read_and_read_again_when_they_change(db, project):
    one, root = project
    before = {p: p.read_bytes() for p in root.rglob("*.md")}
    project_documents.sync(db, one, Letters())
    assert paths(db) == ["README.md", "docs/guide.md"]                                  # not what git leaves out, not what lies outside
    first = Letters.asked
    assert project_documents.sync(db, one, Letters()) == {} and Letters.asked == first
    (root / "docs/guide.md").write_text(GUIDE.replace("slowly", "fast"))
    project_documents.sync(db, one, Letters())
    assert Letters.asked == first + 1 and "fast" in db.query(ProjectPassage).filter(ProjectPassage.text.contains("reads")).one().text
    git(root, "checkout", "-q", "docs/guide.md")                                        # taken back, without a commit
    project_documents.sync(db, one, Letters())
    assert "slowly" in db.query(ProjectPassage).filter(ProjectPassage.text.contains("reads")).one().text
    (root / "docs/guide.md").unlink()
    project_documents.sync(db, one, Letters())
    assert paths(db) == ["README.md"]
    git(root, "checkout", "-q", "docs/guide.md")
    assert {p: p.read_bytes() for p in root.rglob("*.md")} == before


def test_somebody_who_waits_does_not_wait_for_a_long_reading(db, project, monkeypatch):
    one, root = project
    assert project_documents.sync(db, one, Letters(), at_most=1)["later"] > 1 and paths(db) == [] and Letters.asked == 0
    project_documents.sync(db, one, Letters())
    assert len(paths(db)) == 2
    (root / "README.md").write_text("# Larder\n\nNew words.\n")
    assert project_documents.sync(db, one, Letters(), at_most=1) == {}                  # looked a moment ago
    monkeypatch.setattr(settings, "reconcile_on_read_min_interval_seconds", 0)
    assert project_documents.sync(db, one, Letters(), at_most=1)["passages"] == 1


def test_a_long_reading_goes_on_where_it_stood_aside(db, project, monkeypatch):
    from src.workers.runtime import JobYielded
    one, _ = project
    monkeypatch.setattr(project_documents, "PASSAGES_AT_ONCE", 1)

    def back(where):
        raise JobYielded(where)
    monkeypatch.setattr(project_documents, "yield_if_user_active", back)
    with pytest.raises(JobYielded):
        project_documents.sync(db, one, Letters())
    db.rollback()
    some = Letters.asked
    assert len(paths(db)) == 1
    monkeypatch.setattr(project_documents, "yield_if_user_active", lambda where: None)
    project_documents.sync(db, one, Letters())
    assert len(paths(db)) == 2 and Letters.asked > some and project_documents.sync(db, one, Letters()) == {}


def test_found_in_the_project_and_nowhere_else(db, project):
    from src.retrieval.orchestrator import HybridRetrievalOrchestrator
    one, root = project
    project_documents.sync(db, one, Letters())
    look = HybridRetrievalOrchestrator(db, Letters())
    vector = Letters().encode(["how are prices rounded"])[0]
    look._scope_project_id = one.id
    got = look._documents_leg("how are prices rounded", vector, {"project_id": str(one.id)})
    assert "rounded up to five cents" in got[0].text and got[0].file.startswith("docs/guide.md:") and "last changed 20" in got[0].text
    assert got[0].source_type == "document" and got[0].found_by == ("words", "meaning")
    assert look._documents_leg("prices", vector, {"project_id": str(one.id), "only_named": True}) == []
    look._scope_project_id = None
    assert look._documents_leg("prices", vector, {}) == []
    from src.services import projects
    assert projects.project_status(db, str(one.id))["documents"] == ["README.md", "docs/guide.md"]
    assert "searched with every question: README.md, docs/guide.md" in projects.chat_session_start(db, one.id)
    projects.remove_project(db, str(one.id))
    assert paths(db) == [] and (root / "README.md").exists()


def test_switched_off(db, project, monkeypatch):
    monkeypatch.setattr(settings, "project_documents_enabled", False)
    assert project_documents.sync(db, project[0], Letters()) == {} and paths(db) == []
