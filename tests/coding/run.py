"""Does ICE's memory help a coding agent? The same agent and model do the twelve tasks of tasks.py in different situations; hidden checks say what was finished rightly.

    python -m tests.coding.run fill FOLDER                 give a running, empty ICE the earlier sessions (then wait until GET /background shows nothing waiting)
    python -m tests.coding.run do FOLDER SITUATION...      do what is not done yet; stop it at any time
    python -m tests.coding.run show FOLDER                 the table

nothing   the agent has the project and nothing else
asks      ICE is connected as `ice connect` does it: tools at /mcp and the skill; the agent decides whether to ask
given     ICE's memory for the task stands in front of it, as a hook would put it there; no tools
file      the same knowledge as an AGENTS.md kept by hand: what a careful person can do without ICE

ICE is at ICE_URL (http://localhost:8017). The agent is Codex with a model in Ollama (AGENT_MODEL, gpt-oss), in FOLDER/home, never with the person's own settings; it may write in FOLDER/larder only and has no
internet. Repeats: TIMES (2).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import uuid
from pathlib import Path

from tests.coding.sessions import BY_HAND, EARLIER
from tests.coding.tasks import TASKS, passes

HERE = Path(__file__).parent
PROJECT = HERE / "project"
SITUATIONS = ("nothing", "asks", "given", "file")
ICE = os.environ.get("ICE_URL", "http://localhost:8017")
MODEL = os.environ.get("AGENT_MODEL", "gpt-oss:latest")


def ice(method, path, body=None):
    request = urllib.request.Request(ICE + path, None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"}, method=method)
    return json.load(urllib.request.urlopen(request, timeout=300))


def chat(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, f"ice:coding-test:{name}"))


def git(folder, *words):
    subprocess.run(["git", "-c", "user.name=shop", "-c", "user.email=shop@localhost", "-C", str(folder), *words], check=True, capture_output=True)


def workplace(folder: Path) -> Path:
    """The project as it was before the task. The same commit each time, so that ICE knows it."""
    work = folder / "larder"
    if not work.exists():
        shutil.copytree(PROJECT, work, ignore=shutil.ignore_patterns("__pycache__"))
        git(work, "init", "-q")
        git(work, "add", ".")
        git(work, "commit", "-qm", "the shop's stock")
    git(work, "checkout", "-q", "-f", ".")
    git(work, "clean", "-qfdx")
    return work


def fill(folder: Path):
    there = {p["name"] for p in ice("GET", "/projects")}
    if "larder" not in there:
        ice("POST", "/projects", {"name": "larder", "folder": str(workplace(folder))})
    if "bakery" not in there:
        ice("POST", "/projects", {"name": "bakery"})
    for n, (project, session, message, answer) in enumerate(EARLIER):
        ice("PUT", f"/chats/{chat(session)}/memory", {"project": project})
        ice("POST", "/memory/keep", {"conversation_id": chat(session), "id": str(n), "message": message, "answer": answer, "model": "agent"})
    print(len(EARLIER), "exchanges kept")


def home(folder: Path, situation: str) -> Path:
    """A home folder of the agent's own."""
    at = folder / "home" / situation
    (at / ".codex").mkdir(parents=True, exist_ok=True)
    settings = 'web_search = "disabled"\n'
    if situation == "asks":
        settings += f'[mcp_servers.ice]\nurl = "{ICE}/mcp"\ndefault_tools_approval_mode = "approve"\n'
        shutil.copytree(HERE.parents[1] / "src/mcp/skill/ice", at / ".agents/skills/ice", dirs_exist_ok=True)
    (at / ".codex/config.toml").write_text(settings)
    return at


def do(folder: Path, situation: str, task, time_no: int) -> dict:
    work, ask, given = workplace(folder), task.ask, 0
    if situation == "file":
        (work / "AGENTS.md").write_text(BY_HAND)
    if situation == "given":
        here = chat(f"{task.name}-{time_no}")
        ice("PUT", f"/chats/{here}/memory", {"project": "larder"})
        memory = ice("POST", "/memory/recall", {"conversation_id": here, "message": task.ask, "memory_tokens": int(os.environ.get("GIVEN_TOKENS", 2000))})
        text = memory.get("text") or ""
        given = len(text) // 4
        ask = f"{text}\n\n---\n\nThe task: {task.ask}"
    environment = {k: v for k, v in os.environ.items() if not re.match("CODEX|CLAUDE|XDG|OPENAI|OPENROUTER|DATABASE|ICE", k)} | {"HOME": str(home(folder, situation))}
    started = time.time()
    try:
        out = subprocess.run(["codex", "exec", "--json", "--oss", "--local-provider", "ollama", "-m", MODEL, "-s", "workspace-write", "-C", str(work), ask],
                             env=environment, capture_output=True, text=True, timeout=400, stdin=subprocess.DEVNULL).stdout
    except subprocess.TimeoutExpired as late:
        out = (late.stdout or b"").decode()
    seconds = time.time() - started
    events = [json.loads(line) for line in out.splitlines() if line.startswith("{")]
    items = [e["item"] for e in events if e.get("type") == "item.completed"]
    used = next((e["usage"] for e in events if e.get("type") == "turn.completed"), {})
    asked = [i for i in items if i.get("type") == "mcp_tool_call"]
    subprocess.run(["git", "-C", str(work), "add", "-N", "."], capture_output=True)
    return {"right": passes(work, task), "finished": bool(used), "seconds": round(seconds), "read": used.get("input_tokens"), "written": used.get("output_tokens"),
            "steps": sum(i.get("type") in ("command_execution", "file_change", "mcp_tool_call") for i in items), "asked": [[i.get("tool"), i.get("arguments")] for i in asked],
            "memory": given or sum(len(json.dumps(i.get("result") or "")) // 4 for i in asked), "peeked": "tests/coding" in out,
            "said": next((i.get("text", "") for i in reversed(items) if i.get("type") == "agent_message"), ""),
            "work": subprocess.run(["git", "-C", str(work), "diff"], capture_output=True, text=True).stdout}


def results(folder: Path) -> dict:
    file = folder / "results.json"
    return json.loads(file.read_text()) if file.exists() else {}


def show(folder: Path):
    done = results(folder)
    kinds = ("decision", "replaced", "trap", "stopped", "nothing")
    print(f"{'right / done':12}" + "".join(f"{k:>11}" for k in kinds) + f"{'all':>9}{'tokens read':>13}{'memory':>8}{'steps':>7}{'seconds':>9}{'asked ICE':>11}")
    for situation in SITUATIONS:
        mine = [(k.split("|")[1], r) for k, r in done.items() if k.startswith(situation + "|")]
        if not mine:
            continue
        cells = [[r["right"] for name, r in mine if next(t.needs for t in TASKS if t.name == name) == kind] for kind in kinds]
        middle = [sum(r[w] or 0 for _, r in mine) / len(mine) for w in ("read", "memory", "steps", "seconds")]
        print(f"{situation:12}" + "".join(f"{sum(c)}/{len(c)}".rjust(11) for c in cells) + f"{sum(r['right'] for _, r in mine)}/{len(mine)}".rjust(9)
              + f"{middle[0]:13,.0f}{middle[1]:8,.0f}{middle[2]:7.1f}{middle[3]:9.0f}" + f"{sum(bool(r['asked']) for _, r in mine)}/{len(mine)}".rjust(11))


def main(what, folder, *situations):
    folder = Path(folder).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if what == "fill":
        return fill(folder)
    if what == "show":
        return show(folder)
    for time_no in range(int(os.environ.get("TIMES", 2))):
        for task in TASKS:
            for situation in situations or SITUATIONS:      # all situations of a task one after another, so that none has the cooler hour
                key = f"{situation}|{task.name}|{time_no}"
                if key in results(folder):
                    continue
                result = do(folder, situation, task, time_no)
                (folder / "results.part").write_text(json.dumps(results(folder) | {key: result}, indent=1))
                os.replace(folder / "results.part", folder / "results.json")
                print(key, "right" if result["right"] else "wrong", f"{result['seconds']} s", f"{result['read']} tokens", flush=True)
    show(folder)


if __name__ == "__main__":
    main(*sys.argv[1:])
