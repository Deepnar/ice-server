"""How ICE starts in its container: wait for the database, bring it up to date, have the models, then serve.

    python -m src.start
"""
import os
import sys
import time

from sqlalchemy import text

from src.api.config import settings
from src.api.db import engine
from src.paths import resolve

WAIT = 60


def database():
    """Reachable, with pgvector on, and at this version's schema."""
    for left in range(WAIT, -1, -1):
        try:
            with engine.begin() as c:
                c.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            break
        except Exception as exc:  # noqa: BLE001 — still starting, or wrong: said below either way
            if not left:
                raise SystemExit(f"The database did not answer in {WAIT} s ({type(exc).__name__}).") from exc
            time.sleep(1)
    from alembic.config import Config

    from alembic import command
    command.upgrade(Config(resolve("alembic.ini")), "head")


def main():
    print("ICE: preparing the database", flush=True)
    database()
    print("ICE: checking its own models (the first start downloads about 6 GB)", flush=True)
    from src.setup_models import main as models
    models()
    engine.dispose()
    print(f"ICE: starting, answering with {settings.default_fallback_model}", flush=True)
    os.execv(sys.executable, [sys.executable, "-m", "uvicorn", "src.api.main:app", 
                               "--host", os.environ.get("ICE_HOST", "127.0.0.1"), "--port", os.environ.get("ICE_LISTEN", "8000")])


if __name__ == "__main__":
    main()
