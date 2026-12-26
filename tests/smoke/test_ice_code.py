"""`ice code`: lending ICE a folder of code, with docker and curl replaced by programs that only note what they were asked."""
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def ice(tmp_path):
    home, tools, asked = tmp_path / "ice home", tmp_path / "tools", tmp_path / "asked"
    home.mkdir()
    tools.mkdir()
    shutil.copy(ROOT / "ice", home / "ice")
    (home / ".env").write_text("ICE_PORT=8123\n")
    (tools / "docker").write_text(f'#!/bin/bash\necho "docker $*" >> "{asked}"\n')
    (tools / "curl").write_text(f'#!/bin/bash\necho "curl $*" >> "{asked}"\n[[ "$*" == *projects* ]] && {{ cat > "{tmp_path}/sent"; echo \'{{"status": "registered"}}\'; }}; exit 0\n')
    for tool in tools.iterdir():
        tool.chmod(0o755)

    def run(*words, at=tmp_path):
        done = subprocess.run(["bash", str(home / "ice"), *words], cwd=at, env=os.environ | {"PATH": f"{tools}:{os.environ['PATH']}", "HOME": str(tmp_path / "person")}, capture_output=True, text=True)
        return done.returncode, done.stdout + done.stderr
    run.home, run.tmp = home, tmp_path
    return run


def test_a_folder_is_lent_read_only_and_taken_back(ice):
    import yaml
    odd = ice.tmp / 'my "shop" $x é'
    odd.mkdir()
    (ice.tmp / "other").mkdir()
    code, said = ice("code", "add", odd.name)                                # as typed beside it: ICE's own folder is elsewhere
    assert code == 0 and "never change it" in said, said
    assert json.loads((ice.tmp / "sent").read_text()) == {"name": odd.name, "folder": str(odd)}
    assert ice("code", "add", str(ice.tmp / "other"))[0] == 0 and ice("code", "add", str(ice.tmp / "other"))[0] == 0
    lent = yaml.safe_load((ice.home / "compose.override.yml").read_text())["services"]["ice"]["volumes"]
    assert sorted(v["source"].replace("$$", "$") for v in lent) == sorted([str(odd), str(ice.tmp / "other")])
    assert all(v["read_only"] and v["source"] == v["target"] for v in lent)
    assert ice("code", "list")[1].splitlines() == sorted([str(odd), str(ice.tmp / "other")])
    assert ice("code", "remove", str(odd))[0] == 0 and ice("code", "list")[1].strip() == str(ice.tmp / "other")
    assert ice("code", "remove", str(ice.tmp / "other"))[0] == 0 and not (ice.home / "compose.override.yml").exists()


def test_what_is_refused(ice):
    (ice.tmp / "person").mkdir()
    for words, reason in (("add", "Which folder"), ("add nowhere", "no folder"), ("add /", "one project"), (f"add {ice.tmp}/person", "one project"), ("remove other", "does not read"), ("sing", "add FOLDER")):
        code, said = ice("code", *words.split())
        assert code == 1 and reason in said, (words, said)
    mine = ice.home / "compose.override.yml"
    mine.write_text("services: {}\n")
    code, said = ice("code", "add", str(ice.tmp))
    assert code == 1 and "your own" in said and mine.read_text() == "services: {}\n"
