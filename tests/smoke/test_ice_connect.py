"""`ice connect`: the agents' own commands and docker replaced by programs that only note what they were asked; ICE's part of the settings is the real one."""
import json
import os
import shutil
import subprocess
import threading
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def ice(tmp_path):
    import uvicorn
    from starlette.applications import Starlette
    from starlette.routing import Route

    from src.mcp.agents import _hooks
    server = uvicorn.Server(uvicorn.Config(Starlette(routes=[Route("/agents/hooks", _hooks, methods=["POST"])]), port=0, log_level="error"))
    thread = threading.Thread(target=server.run)
    thread.start()
    while not server.started:
        pass
    port = server.servers[0].sockets[0].getsockname()[1]
    home, tools, person = tmp_path / "ice home", tmp_path / "tools", tmp_path / "a person"
    for folder in (home / "src/mcp", tools, person):
        folder.mkdir(parents=True)
    shutil.copy(ROOT / "ice", home / "ice")
    shutil.copytree(ROOT / "src/mcp/skill", home / "src/mcp/skill")
    (home / ".env").write_text(f"ICE_PORT={port}\n")
    for name, word in (("claude", "URL"), ("codex", "url")):
        (tools / name).write_text(f'#!/bin/bash\nat="{tmp_path}/{name}.on"\ncase "$2" in get) [ -f "$at" ] && echo "  {word}: http://localhost:{port}/mcp" ;; add) touch "$at" ;; remove) rm -f "$at" ;; esac\n')
        (tools / name).chmod(0o755)

    def run(*words):
        done = subprocess.run(["bash", str(home / "ice"), *words], env={"PATH": f"{tools}:/usr/bin:/bin", "HOME": str(person)}, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        return done.stdout
    run.person, run.port = person, port
    yield run
    server.should_exit = True
    thread.join()


def test_the_hook_goes_in_beside_what_is_there_and_out_again(ice):
    mine = {"model": "é", "hooks": {"Stop": [{"hooks": [{"type": "command", "command": "say done"}]}], "PreToolUse": [{"matcher": "Bash", "hooks": []}]}}
    settings, codex = ice.person / ".claude/settings.json", ice.person / ".codex/hooks.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps(mine))
    settings.chmod(0o600)
    said = ice("connect", "claude", "codex")
    assert "claude codex from now on" in said and "/hooks" in said
    ice("connect")                                                                       # again: still one of each
    now = json.loads(settings.read_text())
    script = f"{ice.person}/.claude/skills/ice/ice-hook.sh"
    assert [h["command"] for g in now["hooks"]["Stop"] for h in g["hooks"]] == ["say done", f"sh '{script}'"] and len(now["hooks"]["UserPromptSubmit"]) == 1
    assert now["model"] == "é" and now["hooks"]["PreToolUse"] == mine["hooks"]["PreToolUse"] and settings.stat().st_mode & 0o777 == 0o600
    assert f"localhost:{ice.port}/agents/event" in Path(script).read_text() and set(json.loads(codex.read_text())["hooks"]) == {"UserPromptSubmit", "Stop"}
    ice("connect", "--only-ask")
    assert json.loads(settings.read_text()) == mine and not Path(script).exists()
    ice("connect")
    ice("disconnect")
    assert json.loads(settings.read_text()) == mine and json.loads(codex.read_text()) == {} and not (ice.person / ".claude/skills/ice").exists()


def test_a_settings_file_that_cannot_be_read_stays_as_it_is(ice):
    settings = ice.person / ".claude/settings.json"
    settings.parent.mkdir()
    settings.write_text('{"model": 1, // mine\n}')
    assert "could not be changed" in ice("connect", "claude") and settings.read_text() == '{"model": 1, // mine\n}'


def test_the_script_hands_over_what_it_was_given(tmp_path):
    (tmp_path / "curl").write_text(f'#!/bin/bash\nprintf "%s\\n" "$@" > "{tmp_path}/asked"; cat > "{tmp_path}/sent"; exit 7\n')
    (tmp_path / "curl").chmod(0o755)
    done = subprocess.run(["sh", str(ROOT / "src/mcp/skill/ice-hook.sh")], cwd=ROOT, input='{"prompt": "a"}', env=os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}"}, capture_output=True, text=True)
    assert (done.returncode, done.stdout, done.stderr) == (0, "", "") and (tmp_path / "sent").read_text() == '{"prompt": "a"}'
    assert f"X-ICE-Repository: {ROOT}/.git" in (tmp_path / "asked").read_text()
