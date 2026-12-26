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


PI = """
import extension from %s;
const on = {}, ctx = { cwd: %s, sessionManager: { getSessionId: () => "s1" }, model: { id: "m" } };
extension({ on: (name, does) => (on[name] = does) });
const say = (text) => ({ messages: [{ role: "user", content: text }, { role: "assistant", content: [{ type: "thinking", thinking: "x" }, { type: "text", text: "to: " + text }] }, { role: "toolResult", content: [] }] });
on.input({ text: "first", source: "interactive" }, ctx); on.input({ text: "not a person", source: "extension" }, ctx);
on.agent_end(say("first"), ctx); await on.agent_settled({ aborted: false }, ctx);
on.input({ text: "stopped", source: "interactive" }, ctx); on.agent_end(say("stopped"), ctx); await on.agent_settled({ aborted: true }, ctx);
on.input({ text: "second", source: "interactive" }, ctx); await on.agent_settled({ aborted: false }, ctx);
"""


OPENCODE = """
import plugin from %s;
const here = %s, S = (id) => ({ sessionID: id }), at = { directory: here };
const says = (id, text, type = "user", location = at) => ({ type: "session.inbox.enqueued", location, data: { ...S(id), item: { type, payload: { text } } } });
const wrote = (id, text) => ({ type: "session.text.ended", location: at, data: { ...S(id), text } });
const done = (id, how = "succeeded") => ({ type: `session.execution.${how}`, data: S(id) });
async function* events() {
  yield { type: "model.updated", data: {} };
  yield says("s1", "first");
  yield { type: "session.step.started", location: at, data: { ...S("s1"), model: { id: "m" } } };
  yield wrote("s1", "I look."); yield says("helper", "count the files"); yield wrote("helper", "Three."); yield done("helper");
  yield wrote("s1", "Sorted by name."); yield done("s1");
  yield says("s1", "a note of the program", "synthetic"); yield says("s2", "in another folder", "user", { directory: "/elsewhere" }); yield wrote("s2", "no"); yield done("s2");
  yield says("s1", "stopped"); yield done("s1", "interrupted"); yield says("s1", "second"); yield wrote("s1", "Yes."); yield done("s1");
}
plugin.setup({ location: at, event: { subscribe: events }, session: { get: async ({ sessionID }) => (sessionID === "helper" ? { parentID: "s1" } : {}) } });
"""


@pytest.mark.skipif(not shutil.which("node"), reason="the extension is JavaScript")
def test_opencode_gets_one_too_and_a_helper_is_not_the_person(ice, tmp_path):
    import http.server
    came = []

    class Ice(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            came.append((self.headers["X-ICE-Repository"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *said):
            pass
    tool, settings = tmp_path / "tools/opencode", ice.person / ".config/opencode"
    settings.mkdir(parents=True)

    def version(name):
        tool.write_text(f'#!/bin/bash\ncase "$1" in --version) echo "{name}" ;; mcp) echo \'{{"mcp":{{"ice":{{"url":"http://localhost:{ice.port}/mcp"}}}}}}\' > {json.dumps(str(settings / "opencode.json"))} ;; esac\n')
        tool.chmod(0o755)
    extension = settings / "plugins/ice.js"
    version("1.17.13")
    assert "from now on" not in ice("connect", "opencode") and not extension.exists()                                       # version 1 has no such door
    version("opencode v2.0.26")
    assert "opencode from now on" in ice("connect", "opencode") and f"localhost:{ice.port}/agents/event" in extension.read_text()
    ice("disconnect", "opencode")
    assert not extension.exists()
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Ice)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    told = tmp_path / "ice-opencode.mjs"
    told.write_text((ROOT / "src/mcp/skill/ice-opencode.js").read_text().replace("ICE_URL", f"http://127.0.0.1:{server.server_port}"))
    (tmp_path / "try-opencode.mjs").write_text(OPENCODE % (json.dumps(str(told)), json.dumps(str(ROOT))))
    done = subprocess.run(["node", str(tmp_path / "try-opencode.mjs")], capture_output=True, text=True, timeout=30)
    server.shutdown()
    assert done.returncode == 0, done.stderr
    assert {at for at, _ in came} == {f"{ROOT}/.git"} and {event["session_id"] for _, event in came} == {"s1"}
    assert [(e["hook_event_name"], e.get("prompt") or e.get("last_assistant_message")) for _, e in came] == [
        ("UserPromptSubmit", "first"), ("Stop", "Sorted by name."), ("UserPromptSubmit", "stopped"), ("UserPromptSubmit", "second"), ("Stop", "Yes.")]


@pytest.mark.skipif(not shutil.which("node"), reason="Pi runs on node")
def test_pi_gets_an_extension_that_tells_what_was_said_and_answered(ice, tmp_path):
    import http.server
    came = []

    class Ice(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            came.append((self.headers["X-ICE-Repository"], json.loads(self.rfile.read(int(self.headers["Content-Length"])))))
            self.send_response(200)
            self.end_headers()

        def log_message(self, *said):
            pass
    (tmp_path / "tools/pi").write_text(f'#!/bin/bash\nat="{tmp_path}/pi.on"\ncase "$2" in list) [ -f "$at" ] && echo "  ice http://localhost:{ice.port}/mcp" ;; add) touch "$at" ;; remove) rm -f "$at" ;; esac\n')
    (tmp_path / "tools/pi").chmod(0o755)
    extension = ice.person / ".pi/agent/extensions/ice.js"
    assert "pi from now on" in ice("connect", "codex", "pi") and f"localhost:{ice.port}/agents/event" in extension.read_text()
    ice("connect", "--only-ask", "pi")
    assert not extension.exists() and (ice.person / ".agents/skills/ice/ice-hook.sh").exists()                              # Codex keeps its own
    extension.write_text("mine")
    assert "sessions are not kept" in ice("connect", "pi") and extension.read_text() == "mine"
    ice("disconnect", "pi")
    assert extension.read_text() == "mine"
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Ice)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    told = tmp_path / "ice.mjs"
    told.write_text((ROOT / "src/mcp/skill/ice-pi.js").read_text().replace("ICE_URL", f"http://127.0.0.1:{server.server_port}"))
    (tmp_path / "try.mjs").write_text(PI % (json.dumps(str(told)), json.dumps(str(ROOT))))
    done = subprocess.run(["node", str(tmp_path / "try.mjs")], capture_output=True, text=True, timeout=30)
    server.shutdown()
    assert done.returncode == 0, done.stderr
    assert {at for at, _ in came} == {f"{ROOT}/.git"} and {event["session_id"] for _, event in came} == {"s1"}
    assert [(e["hook_event_name"], e.get("prompt") or e.get("last_assistant_message")) for _, e in came] == [
        ("UserPromptSubmit", "first"), ("Stop", "to: first"), ("UserPromptSubmit", "stopped"), ("UserPromptSubmit", "second")]
