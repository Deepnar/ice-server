"""Smoke controls, including explicitly isolated SQL/snapshot controls.

Every test is tagged automatically (no test file declares it):
  db       — the module needs a disposable database (ICE_TEST_DATABASE)
  quick    — no database

Quick, per commit:      uv run --no-sync pytest tests/smoke -q -m quick
Full suite (before long runs and pushes):
  uv run --no-sync python tests/support/disposable_database.py -m pytest tests/smoke -q
"""

import pathlib
import re
import sys

import pytest

# Repo root on sys.path (same convention as the standalone tests/ scripts).
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

DATABASE = re.compile(r"ICE_TEST_DATABASE|SessionLocal() as|disposable_database|empty_replay_database")


def pytest_configure(config):
    for name, text in (("quick", "ICE code without a database"),
                       ("db", "needs a disposable ICE_TEST_DATABASE")):
        config.addinivalue_line("markers", f"{name}: {text}")


def pytest_collection_modifyitems(items):
    groups = {}
    for item in items:
        path = pathlib.Path(str(item.fspath))
        if path not in groups:
            source = path.read_text()
            groups[path] = bool(DATABASE.search(source))
        item.add_marker("db" if groups[path] else "quick")


@pytest.fixture
def empty_replay_database(monkeypatch):
    """A genuinely empty store for one test, inside the disposable server the suite was started with."""
    import os
    import uuid
    from types import SimpleNamespace as NS

    from sqlalchemy import create_engine, text
    from sqlalchemy.engine import make_url
    from sqlalchemy.orm import sessionmaker

    from src.api import db as database
    from src.api.config import settings
    from src.memory import embedder as embedding_module
    from src.memory.models import Base
    from src.workers import post_flight

    controlled = NS(encode=lambda *_a, **_k: [1.0] + [0.0] * (settings.embedding_dim - 1))
    monkeypatch.setattr(embedding_module, "get_embedder", lambda: controlled)
    source = make_url(settings.database_url)
    assert (os.environ.get("ICE_TEST_DATABASE", "").startswith("ice_test_")
            and source.database == os.environ["ICE_TEST_DATABASE"])
    name = "ice_test_" + uuid.uuid4().hex
    admin = create_engine(source.set(database="postgres"), isolation_level="AUTOCOMMIT")
    engine, created = None, False
    try:
        with admin.connect() as conn:
            conn.execute(text(f'CREATE DATABASE "{name}"'))
        created = True
        target = source.set(database=name)
        engine = create_engine(target)
        with engine.begin() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
        Base.metadata.create_all(engine)
        sessions = sessionmaker(bind=engine)
        for module in (database, post_flight):
            monkeypatch.setattr(module, "SessionLocal", sessions)
        monkeypatch.setattr(settings, "database_url", target.render_as_string(hide_password=False))
        monkeypatch.setenv("ICE_TEST_DATABASE", name)
        yield
    finally:
        if engine is not None:
            engine.dispose()
        if created:
            with admin.connect() as conn:
                conn.execute(text(f'DROP DATABASE "{name}" WITH (FORCE)'))
        admin.dispose()
